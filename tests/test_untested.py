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
"""Parts of the repository that no other test entered or held to anything: each is run here once, on made-up data.

    python -m pytest tests/test_untested.py        or        python tests/test_untested.py [WORD ...]

  the tests' own directory   by default one that other accounts can enter (the data scripts' tests ask what another account
                             reads below it), removed at the end; a directory that is named is used as it is
  a process that has ended   is not alive to the tests in either of its last states (Z; X while it is taken off the table)
  the ignore files           what a person puts into the checkout is passed over by git and by a plain image build, and
                             only at the top of the checkout; nothing git holds is named by a pattern
  the check before a push    in the notes of runs (why a session was run again) it finds how those who made the runs speak
                             of the person they made them for, and nowhere else takes the same words for that
  the page library           vendor/3dmol is the bundle of the release VERSIONS.md names, with the notices of that release
  Codex token counts         of a session that ends at the time limit: read from the program's own record (streams.py)
  structure files            the readers of mmCIF and FASTA files and the mapping of one sequence onto another (pdbio.py),
                             which the builds of the datasets use
  the scorer as a program    python dfbench/scoring/score.py MODEL REFERENCE [--ranges ...]
  dfb --docker               the process becomes the docker command (a stand-in for docker here); a job file says whether
                             its runs need this machine's Docker
  the proxy                  bytes pass both ways to a host of the list and are counted; every other request is refused
  the builds of the datasets build_set.py and public_results.py (CASP12) and build_refs.py (CASP16) on made-up downloads:
                             every way a unit gets its reference, every reason a unit is left out, the organisers' results

No model, no Docker, nothing asked of the network: the proxy's host stands on this machine, and the builds are given a
`curl` that fetches nothing. A test that needs the sandbox, the scorer or numpy is skipped without it.
"""
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import __version__  # noqa: E402
from dfbench import config as C  # noqa: E402
from dfbench import streams  # noqa: E402


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def read(*parts):
    with open(os.path.join(T.REPO, *parts)) as f:
        return f.read()


def wait_for(what, seconds, said):
    end = time.time() + seconds
    while not what():
        assert time.time() < end, f"waited {seconds} seconds for {said}"
        time.sleep(0.05)


# ------------------------------------------------------------------------------------------------ where the tests write
def test_the_tests_own_directory_can_be_entered_by_other_accounts_and_is_gone_at_the_end():
    d = T.scratch("untested_base")
    code = ("import os, stat, sys\nsys.path.insert(0, sys.argv[1])\nimport support as T\nb = T.base()\n"
            "open(os.path.join(T.scratch('one_test'), 'written'), 'w').close()\nprint(oct(stat.S_IMODE(os.stat(b).st_mode)), b)\n")

    def tests_run(**env):
        """A process of tests with these settings -> (the mode of the directory it wrote under, that directory)."""
        e = {k: v for k, v in os.environ.items() if k not in ("DFB_TEST_DIR", "DFB_TEST_KEEP")}
        r = subprocess.run([sys.executable, "-c", code, T.TESTS], capture_output=True, text=True, timeout=120, cwd=d, env=dict(e, TMPDIR=d, **env))
        assert r.returncode == 0, r.stderr[-2000:]
        return r.stdout.strip().split(" ", 1)

    # tempfile makes a directory for its owner alone: what another account can read below it could then not be asked, and the
    # tests of the data scripts that ask it failed wherever DFB_TEST_DIR was not set
    mode, made = tests_run()
    assert os.path.dirname(made) == os.path.realpath(d) and os.path.basename(made).startswith("dfb_tests_"), made
    assert mode == "0o755", f"the tests' own directory has the mode {mode}"
    assert not os.path.exists(made), "it is removed when the tests end"
    mode, kept = tests_run(DFB_TEST_KEEP="1")
    assert mode == "0o755" and os.path.isfile(os.path.join(kept, "one_test", "written")), "DFB_TEST_KEEP keeps it"
    given = os.path.join(d, "given")
    os.mkdir(given)
    os.chmod(given, 0o700)
    mode, used = tests_run(DFB_TEST_DIR=given)
    assert (mode, used) == ("0o700", os.path.realpath(given)) and os.path.isfile(os.path.join(given, "one_test", "written")), \
        "a directory that is named is used as it is, and stays: its mode is its owner's choice"


# ------------------------------------------------------------------------------------------------ which processes the tests take for ended
def test_a_process_that_is_being_taken_off_the_table_is_not_alive_to_the_tests():
    """A process that has ended stays on the table of processes until whoever inherited it takes it off: as Z, and as X for
    the instant in which that happens. The tests asked for Z alone. A test that waits for `not T.alive(pid)` and then
    asserts it asks twice in a row: Z, then X, was no and then yes, and a test of a gateway that had ended failed in
    one run of the whole suite among many. Asked here of a made-up table with one process in each state; the stand-ins
    for docker of the fleet's tests ask the same of their "containers", each in its own text."""
    d = T.scratch("untested_alive")
    states = dict(S=True, R=True, D=True, T=True, Z=False, X=False, x=False)      # the state as /proc/PID/stat names it: is such a process alive
    for k, state in enumerate(states, 1000):                             # (the name of the program stands in brackets, and may hold one)
        write(os.path.join(d, str(k), "stat"), f"{k} (a name) with a bracket) {state} 1 {k} {k} 0 -1 4194560 100 0 0 0 0 0 0 0 20 0 1 0 1 0 0\n")
    said = {state: T.alive(k, d) for k, state in enumerate(states, 1000)}
    assert said == states, f"alive() of a process in each state: {said}"
    assert not T.alive(999, d) and T.alive(os.getpid()), "a process that is not on the table; this process"
    for name in ("test_fleet.py", "test_fleet_isolation.py"):
        up = re.search(r"^def up\(name\):\n(?:    .*\n)+", read("tests", name), re.M)
        assert up, f"tests/{name}: its stand-in for docker has no up() any more"
        there = dict(pid_of=lambda k: k, noted=lambda k, what: k, open=lambda path: open(path.replace("/proc", d, 1)))      # (the table it reads: the made-up one)
        exec(up.group(), there)
        said = {state: there["up"](k) for k, state in enumerate(states, 1000)}
        assert said == states and not there["up"](999), f"tests/{name}, up() of a container whose process is in each state: {said}"


# ------------------------------------------------------------------------------------------------ what git and an image build pass over
def git(*words):
    try:
        return subprocess.run(["git", "-C", T.REPO, *words], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None


def patterns(name):
    return [x.strip() for x in read(name).split("\n") if x.strip() and not x.startswith("#")]


# what the documents tell a person to put into the checkout, or what the code puts there: never the repository's
PUT_THERE = ("machine.json",                                             # README.md: this machine's settings
             "nodes.toml",                                               # README.md, docs/scaling.md: `--nodes nodes.toml`, with the names of one's machines and how to reach them
             "runs/a_run/run.json", "replays/a_run/index.html",          # where runs and their pages are written when no directory is named
             "data/casp/raw12/targetlist.csv",                           # datasets/casp12/build: the downloads, when the scripts are given no directory
             "datasets/casp12/exclude_proposed.txt",                     # ... and what its screening proposes (exclude.txt, which decides, is the repository's)
             "dfbench/scoring/bin/TMscore", "datasets/casp16/references/T1201-D1.pdb", "docker/context/node.tar.xz",
             "dfbench/__pycache__/config.cpython-311.pyc", "tests/.pytest_cache/README.md")
# ... of which these are often links to a disk with more room
LINKED = ("runs", "replays", "data", "datasets/casp16/references", "dfbench/scoring/bin", "docker/context")
# ... and what is the repository's own although a part of its path is one of those names
OWN = ("docs/runs/a_page.md", "scripts/data/a_script.py", "tests/replays/a_test.py", "tests/jobs/a_test.py", "jobs/a_file.toml", "configs/nodes.toml",
       "configs/nodes.example.toml", "docs/machine.json", "machine.example.json", "docker/machine.docker.json", "results/published/a_run/run.json",
       "datasets/casp12/exclude.txt", "datasets/casp12/set.json")


def test_what_a_person_puts_into_the_checkout_is_passed_over_and_nothing_git_holds_is():
    # the two files by their lines: what stands at the top of the checkout is named from the top (`/name`), so that a
    # directory of the same name further down (scripts/data, a later docs/runs) does not vanish from git without a word
    ignore, docker = patterns(".gitignore"), patterns(".dockerignore")
    top = [x.strip("/") for x in ignore if x.startswith("/")]
    assert {"machine.json", "nodes.toml", "runs", "replays", "data"} <= set(top), top
    assert not [x for x in ignore if "/" not in x.rstrip("/") and x.rstrip("/") in ("machine.json", "nodes.toml", "runs", "replays", "data", "jobs")], \
        "a name of the top of the checkout is given without its slash, or names what nothing writes"
    # a plain `docker build .` sends none of them to the builder either (in that file a name without `**/` is one of the top);
    # docker/context is not asked for here: its files are what a build is given in place of downloads (docker/Dockerfile)
    sent = set(top) - {"docker/context"} - {x.rstrip("/") for x in docker}
    assert not sent, f"not in .dockerignore: {sorted(sent)}"
    assert not [x for x in docker if x.rstrip("/") == "jobs"]
    if not shutil.which("git"):
        T.skip("git is not on this machine: what it passes over cannot be asked")
    # What git itself makes of the file, in two made-up checkouts that hold nothing but it: one with the things a person puts
    # there and with files of the repository's own; one in which the large things are links. What git would take with
    # `git add -A` is also what `dfb fleet setup` sends to every node.
    d = T.scratch("untested_ignore")
    plain, linked = os.path.join(d, "plain"), os.path.join(d, "linked")

    def would_take(checkout):
        shutil.copy(os.path.join(T.REPO, ".gitignore"), checkout)
        made = subprocess.run(["git", "init", "-q", checkout], capture_output=True, text=True, timeout=120)
        r = subprocess.run(["git", "-C", checkout, "ls-files", "--others", "--exclude-standard"], capture_output=True, text=True, timeout=120)
        assert made.returncode == 0 and r.returncode == 0, made.stderr + r.stderr
        return sorted(x for x in r.stdout.splitlines() if x != ".gitignore")

    for p in PUT_THERE + OWN:
        write(os.path.join(plain, p), "made-up\n")
    assert would_take(plain) == sorted(OWN), "git takes the repository's own files, and nothing a person or a machine put beside them"
    write(os.path.join(d, "a_disk_with_room", "file"), "made-up\n")
    for p in LINKED:
        os.makedirs(os.path.dirname(os.path.join(linked, p)), exist_ok=True)
        os.symlink(os.path.join(d, "a_disk_with_room"), os.path.join(linked, p))
    assert would_take(linked) == [], "a link is passed over like the directory it stands for (git would take the link, with the path it leads to)"
    # ... and in this checkout, where it is one: nothing git holds is named by a pattern
    r = git("rev-parse", "--show-toplevel")
    if r is not None and r.returncode == 0 and os.path.realpath(r.stdout.strip()) == os.path.realpath(T.REPO):
        held = git("ls-files", "-ci", "--exclude-standard")
        assert held.returncode == 0 and not held.stdout.strip(), f"git holds files that a pattern of .gitignore names: {held.stdout.split()[:5]}"


# ------------------------------------------------------------------------------------------------ the check before a push, in the notes of runs
def test_the_check_before_a_push_reads_the_notes_of_runs_for_how_their_makers_speak():
    """Whoever makes runs writes notes into them (why a session was run again), and may speak there of the person the runs
    were made for. Published records held such a note, and the check passed them. The words are looked for in those notes
    alone: the same words in a document, in code, in a description or in what a session said name whoever uses a program."""
    d = T.scratch("untested_private_notes")
    repo = os.path.join(d, "repo")
    for f in ("scripts/check_private.py", "dfbench/__init__.py", "dfbench/config.py", "dfbench/publish.py"):
        os.makedirs(os.path.dirname(os.path.join(repo, f)), exist_ok=True)
        shutil.copy(os.path.join(T.REPO, f), os.path.join(repo, f))
    owner, user = "the " + "owner", "the " + "user"                      # (put together here: this file holds neither form)
    run = os.path.join(repo, "results", "published", "r1")
    write(run + "/repairs.jsonl", json.dumps(dict(targets=["M1"], retry=f"as {user} would", why={"M1": f"stopped by a safeguard: one more attempt on {owner}'s word"})) + "\n"
          + json.dumps(dict(targets=["M2"], why={"M2": "the connection to the model failed"}, note=f"scored by hand. {user.capitalize()} asked for it")) + "\n")
    write(run + "/reruns.json", json.dumps({"M3": dict(kind="by hand", why=f"{owner} wanted a second look", kept="units.before_retry_1.jsonl")}, indent=1))
    write(run + "/rescored.jsonl", json.dumps(dict(target="M4", why="scored again after the writer was corrected")) + "\n")
    # ... and where the same words are no note about a run
    write(run + "/run.json", json.dumps(dict(name="r1", harness_file=dict(about=f"The program asks {user} before it writes a file.", files={"rules.md": f"Never ask {user}."})), indent=1))
    write(run + "/units.jsonl", json.dumps(dict(unit="M1-D1", target="M1", last=f"I did what {user} asked; {owner} of the data may differ.")) + "\n")
    write(repo + "/docs/page.md", f"What {user} of a program sees, and what {owner} of a machine must allow.\n")
    write(repo + "/agents/some/agent.json", json.dumps(dict(about=f"Asks {user} for nothing.", why="because")))

    def check():
        r = subprocess.run([sys.executable, os.path.join(repo, "scripts", "check_private.py")], capture_output=True, text=True, timeout=120, cwd=d)
        return r.returncode, r.stdout.splitlines(), r.stderr

    code, out, err = check()
    assert code == 1 and sorted(out[:-1]) == sorted([f"results/published/r1/repairs.jsonl:1: {owner}", f"results/published/r1/repairs.jsonl:2: {user.capitalize()}",
                                                    f"results/published/r1/reruns.json: a note holds {owner}"]) and out[-1] == "3 places look private", (out, err)
    # with other words in the three notes (what `dfb publish --reword` writes) nothing is left, and the check says what it looked for
    for name in ("repairs.jsonl", "reruns.json"):
        with open(os.path.join(run, name)) as f:
            text = f.read()
        for old, new in ((f"on {owner}'s word", "by hand"), (f"{user.capitalize()} asked for it", "It was asked for"), (f"{owner} wanted", "one wanted")):
            text = text.replace(old, new)
        write(os.path.join(run, name), text)
    code, out, err = check()
    assert code == 0 and len(out) == 1 and out[0].startswith("nothing of what is looked for was found") and f"in the notes of runs `{owner}` and `{user}`" in out[0], (out, err)


# ------------------------------------------------------------------------------------------------ the library of the replay pages
# vendor/3dmol: the bundle and the two notices of the npm package 3dmol 2.4.2 (build/3Dmol-min.js, build/3Dmol-min.js.LICENSE.txt,
# and LICENSE, kept here under a name that says whose it is), by their SHA-256
LIBRARY = {"3Dmol-min.js": "06b6d2fc7d418e8bef62a32cca44373ff21b2b787bd377613dd4039394a4e9ff",
           "3Dmol-min.js.LICENSE.txt": "a19e941278b24712966bd9eb2de7692707a4a2c65dc0a831106f728497089396",
           "3Dmol.js.LICENSE.txt": "4c6eaaed856f3f28a3b1a98e74f4a8a71618de7d51ea4155c29f6f793bcef861"}


def test_the_page_library_comes_with_the_notices_of_its_release():
    d = os.path.join(T.REPO, "vendor", "3dmol")
    assert sorted(os.listdir(d)) == sorted(LIBRARY), "the bundle is passed on with its notices, and with nothing else"
    for name, sha in LIBRARY.items():
        with open(os.path.join(d, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == sha, f"vendor/3dmol/{name} is not the file of the release (it must stay as it came: no editor, no clean-up of spaces)"
    with open(os.path.join(d, "3Dmol-min.js"), "rb") as f:
        head = f.read(200).decode()
    assert head.startswith("/*! For license information please see 3Dmol-min.js.LICENSE.txt */"), "the bundle holds no notice itself: it names the file beside it"
    assert "3dmol v2.4.2" in read("vendor", "3dmol", "3Dmol-min.js.LICENSE.txt") and "3Dmol.js 2.4.2" in read("VERSIONS.md"), "the release the notices are of is the one VERSIONS.md names"


# ------------------------------------------------------------------------------------------------ the token counts of a Codex session
def counts(k):
    return {"input_tokens": 1000 * k, "cached_input_tokens": 600 * k, "output_tokens": 90 * k, "reasoning_output_tokens": 40 * k, "total_tokens": 1090 * k}


def record(path, *usages, more=""):
    """A record of the kind the Codex CLI keeps of a session in its home: one line per event, some of them the token counts so far."""
    lines = [json.dumps({"type": "session_meta", "payload": {"id": "made-up"}})]
    for u in usages:
        lines.append(json.dumps({"type": "response_item", "payload": {"type": "message", "role": "assistant"}}))
        lines.append(json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": u, "last_token_usage": counts(1)}}}))
    write(path, "\n".join(lines) + "\n" + more)


READ = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens", "reasoning_output_tokens")      # what a closing record of the CLI names


def test_codex_token_counts_are_the_last_ones_of_the_newest_record():
    d = T.scratch("untested_codex_tokens")
    assert streams._codex_tokens(os.path.join(d, "no-such-session")) is None
    home = os.path.join(d, "cfg", "sessions")
    record(os.path.join(home, "2026", "01", "02", "rollout-earlier.jsonl"), counts(1), counts(9))
    os.utime(os.path.join(home, "2026", "01", "02", "rollout-earlier.jsonl"), (time.time() - 3600,) * 2)
    record(os.path.join(home, "2026", "01", "03", "rollout-later.jsonl"), counts(1), counts(2), counts(3))
    write(os.path.join(home, "2026", "01", "03", "notes-of-another-kind.jsonl"), json.dumps({"payload": {"type": "token_count", "info": {"total_token_usage": counts(7)}}}) + "\n")
    got = streams._codex_tokens(d)
    assert got == {k: counts(3).get(k) for k in READ} and got["cache_write_input_tokens"] is None and "total_tokens" not in got, got
    # a record without counts, and one whose last counts are not whole (the program was ended while it wrote): no counts, and no error
    for name, usages, more in (("none", (), ""), ("cut", (counts(1),), '{"type": "event_msg", "payload": {"type": "token_count", "info": {"total_tok'),
                               ("empty", (counts(1),), json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": None}}) + "\n")):
        one = os.path.join(d, name)
        record(os.path.join(one, "cfg", "sessions", "rollout-x.jsonl"), *usages, more=more)
        assert streams._codex_tokens(one) is None, name


class WithoutTheGrace:
    """Stands where session.py finds `threading` (as in tests/test_run.py): a session is ended when its minutes are over
    instead of three minutes later. Those three minutes are a fixed wait; nothing else is changed."""

    def __getattr__(self, name):
        return getattr(threading, name)

    @staticmethod
    def Timer(seconds, function):
        return threading.Timer(max(0.0, seconds - 180), function)


# What the Codex CLI does in a session that is ended at its time limit, as far as the examiner can tell: it has said
# something, it has written the counts so far into the record in its home, and it prints no closing record.
LIKE_CODEX = r'''
import json, os, time
home = os.path.join(os.environ["CODEX_HOME"], "sessions", "2026", "01", "03")
os.makedirs(home)
with open(os.path.join(home, "rollout-made-up.jsonl"), "w") as f:
    for k in (1, 2):
        f.write(json.dumps({"type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage":
                {"input_tokens": 1000 * k, "cached_input_tokens": 600 * k, "output_tokens": 90 * k, "reasoning_output_tokens": 40 * k, "total_tokens": 1090 * k}}}}) + "\n")
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "I begin."}}), flush=True)
time.sleep(100000)
'''


def test_a_codex_session_ended_at_the_time_limit_has_the_token_counts_of_the_programs_own_record():
    T.needs_sandbox()
    from dfbench import session
    d = T.scratch("untested_codex_session")
    agent = os.path.join(d, "agents", "like-codex")
    write(os.path.join(agent, "agent.json"), json.dumps(dict(T.read_json(os.path.join(T.PROBE, "agent.json")), stream="codex", endpoints={"none": {}},
                                                           env={"CODEX_HOME": "{PRIVATE}/cfg"})))
    session.threading = WithoutTheGrace()
    try:
        res, lines, wd = T.probe(d, LIKE_CODEX, agent=agent, minutes=0.05)
    finally:
        session.threading = threading
    assert (res["stop"], res["ok"], res["final"]) == ("time limit", False, "I begin."), res
    assert res["tokens"] == {k: counts(2).get(k) for k in READ}, f"the counts the program had written by the time it was ended: {res['tokens']}"
    assert T.read_json(wd + ".trace/result.json")["tokens"] == res["tokens"]


# ------------------------------------------------------------------------------------------------ structure and sequence files
def needs_numpy():
    try:
        import numpy  # noqa: F401
    except ImportError:
        T.skip("the readers of structure files need numpy, which this Python lacks")


COLUMNS = ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id",
           "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num")
# a made-up entry: chain X (entity 1: M A M G K, the third a selenomethionine, the fourth of two kinds) numbered from 101 by its
# authors, with an insertion code; chain Y (entity 2); a water; a second model
ATOMS = """
ATOM   1  N  N    . MET A 1 1 ? 1.000 2.000 3.000 1.00 10.50 101 X 1
ATOM   2  C  CA   . MET A 1 1 ? 2.000 2.000 3.000 1.00 11.50 101 X 1
ATOM   3  C  CA   A ALA A 1 2 ? 3.000 2.000 3.000 0.60 12.00 102 X 1
ATOM   4  C  CA   B ALA A 1 2 ? 3.500 2.500 3.000 0.40 12.00 102 X 1
ATOM   5  C  CB   A ALA A 1 2 ? 3.000 3.000 3.000 0.60 12.00 102 X 1
HETATM 6  C  CA   . MSE A 1 3 ? 4.000 2.000 3.000 1.00 13.00 103 X 1
HETATM 7  SE SE   . MSE A 1 3 ? 4.000 4.000 3.000 1.00 13.00 103 X 1
ATOM   8  C  CA   . GLY A 1 4 A 5.000 2.000 3.000 0.70 14.00 103 X 1
ATOM   9  C  CA   . SER A 1 4 A 5.100 2.100 3.000 0.30 14.00 103 X 1
ATOM   10 O  "O5'" . LYS A 1 5 ? 6.000 2.000 3.000 1.00 15.00 104 X 1
ATOM   11 C  CA   . GLY B 2 1 ? 9.000 9.000 9.000 1.00 20.00 1   Y 1
HETATM 12 O  O    . HOH C 3 . ? 0.000 0.000 0.000 1.00 30.00 201 X 1
HETATM 13 ZN ZN   . ZN  D 4 1 ? 0.000 0.000 0.000 1.00 30.00 301 X 1
ATOM   14 N  N    . MET A 1 1 ? 7.000 7.000 7.000 1.00 10.50 101 X 2
"""
ENTRY = ("data_MADE\n#\n_entry.id MADE\n#\nloop_\n_entity_poly.entity_id\n_entity_poly.type\n_entity_poly.pdbx_seq_one_letter_code\n1 'polypeptide(L)'\n;MA(MSE)\nGK\n;\n"
         "2 'polypeptide(L)' G\n#\nloop_\n_entity_poly_seq.entity_id\n_entity_poly_seq.num\n_entity_poly_seq.mon_id\n_entity_poly_seq.hetero\n"
         "1 1 MET n\n1 2 ALA n\n1 3 MSE n\n1 4 GLY y\n1 4 SER y\n1 5 LYS n\n2 1 GLY n\n#\nloop_\n" + "".join(f"_atom_site.{c}\n" for c in COLUMNS) + ATOMS.lstrip("\n") + "#\n")


def test_the_readers_of_structure_and_sequence_files():
    needs_numpy()
    from dfbench.scoring import pdbio
    d = T.scratch("untested_files")
    lines = ENTRY.split("\n")
    # a table of an mmCIF file: its columns, its rows (a value in quotes, a text of several lines), where it ends
    cols, rows, after = pdbio._cif_loop(lines, lines.index("loop_"))
    assert cols == ["_entity_poly.entity_id", "_entity_poly.type", "_entity_poly.pdbx_seq_one_letter_code"] and lines[after] == "#"
    assert rows == [["1", "polypeptide(L)", "MA(MSE) GK"], ["2", "polypeptide(L)", "G"]], rows
    for name, opened in (("made.cif", open), ("made.cif.gz", gzip.open)):                 # as it is, and as the PDB distributes it
        with opened(os.path.join(d, name), "wt") as f:
            f.write(ENTRY)
        chains, sequences, entity = pdbio.read_mmcif(os.path.join(d, name))
        assert sequences == {"1": "MAMGK", "2": "G"}, f"a modified residue has the letter of its parent, of two kinds at one place the first counts: {sequences}"
        assert entity == {"X": "1", "Y": "2"} and sorted(chains) == ["X", "Y"], "chains by the names their authors gave; water and ions are no residues"
        x = chains["X"]
        assert [(r["resnum"], r["icode"], r["label_seq"], r["resname"]) for r in x] == \
            [(101, "", 1, "MET"), (102, "", 2, "ALA"), (103, "", 3, "MSE"), (103, "A", 4, "GLY"), (104, "", 5, "LYS")], x
        assert [[a[0] for a in r["atoms"]] for r in x] == [["N", "CA"], ["CA", "CB"], ["CA", "SE"], ["CA"], ["O5'"]], \
            "the first model, the first place of an atom, the first kind of a residue"
        assert x[1]["atoms"][0][1] == "C" and list(x[1]["atoms"][0][2]) == [3.0, 2.0, 3.0] and x[1]["atoms"][0][3] == 12.0 and x[0]["atoms"][0][3] == 10.5
        assert [(r["resnum"], r["label_seq"], r["chain"]) for r in chains["Y"]] == [(1, 1, "Y")]
    # sequences: the name is the first word of the header, lines are joined, a name that comes twice keeps its first sequence
    fasta = write(os.path.join(d, "targets.txt"), ">T0901 made-up, 12 residues\nACDEFG\nHIKLMN\n>T0902\nPQRST\n>T0901 once more\nWWWW\n>T0903\n\nVWY\n")
    assert pdbio.read_fasta(fasta) == {"T0901": "ACDEFGHIKLMN", "T0902": "PQRST", "T0903": "VWY"}
    # one sequence onto another that is nearly the same: equal stretches, and a stretch of the same length between two of them
    same = "ACDEFGHIKLMNPQRSTVWY"
    assert pdbio.seq_map(same, same) == [(i, i) for i in range(20)]
    assert pdbio.seq_map("GSHM" + same, same) == [(i + 4, i) for i in range(20)], "a tag before the sequence: every residue four places on"
    assert pdbio.seq_map(same[:9] + "X" + same[10:], same) == [(i, i) for i in range(20)], "one residue of another kind is paired with its place"
    longer = pdbio.seq_map(same[:10] + "GGG" + same[10:], same)
    assert longer == [(i, i) for i in range(10)] + [(i + 3, i) for i in range(10, 20)], "three residues more in the middle are paired with nothing"
    assert pdbio.seq_map("AAAA", "CCCC") == []


def test_the_scorer_as_a_program():
    T.needs_scorer()
    from dfbench.scoring.score import evaluate
    d = T.scratch("untested_scorer")
    seq = T.sequence(11, 60)
    ref, model = write(os.path.join(d, "ref.pdb"), T.pdb(seq, None, None, T.REFERENCE_ATOMS)), write(os.path.join(d, "model.pdb"), T.pdb(seq, 30))
    program = os.path.join(C.PACKAGE, "scoring", "score.py")

    def printed(*more):
        r = subprocess.run([sys.executable, program, model, ref, *more], capture_output=True, text=True, timeout=300, cwd=d)
        assert r.returncode == 0, r.stderr[-2000:]
        return dict(line.split(None, 1) for line in r.stdout.splitlines())

    whole, part = evaluate(model, ref), evaluate(model, ref, [[1, 20], [41, 60]])
    assert printed() == {k: str(v) for k, v in whole.items()} and 0 < whole["GDT_TS"] < 100 and whole["n_model_residues_in_unit"] == 60, whole
    # with ranges: the model's residues of those ranges alone, against the reference as it is
    assert printed("--ranges", "1-20,41-60") == {k: str(v) for k, v in part.items()} and (part["n_model_residues_in_unit"], part["n_ref_residues"]) == (40, 60), part
    assert part["GDT_TS"] < whole["GDT_TS"], (part["GDT_TS"], whole["GDT_TS"])
    r = subprocess.run([sys.executable, program, "--help"], capture_output=True, text=True, timeout=300, cwd=d)
    assert r.returncode == 0 and "--ranges" in r.stdout and "GDT_TS" in r.stdout


# ------------------------------------------------------------------------------------------------ dfb --docker
def test_dfb_docker_becomes_the_docker_command():
    d = T.scratch("untested_docker")
    stand_in = write(os.path.join(d, "bin", "docker-stand-in"), "#!/bin/sh\nprintf '%s\\n' \"$@\" > \"$STAND_IN_SAW\"\necho what the container printed\nexit 7\n")
    os.chmod(stand_in, 0o755)
    write(os.path.join(d, "machine.json"), "{}")
    saw, runs = os.path.join(d, "saw.txt"), os.path.join(d, "the runs")
    env = {k: v for k, v in os.environ.items() if k not in ("DFB_DOCKER", "DFB_IMAGE", "DFB_SESSION_IMAGE", "DOCKER_HOST", "ISOLATION", "GOOGLE_APPLICATION_CREDENTIALS", "CODEX_AUTH_FILE")}
    # (a home without logins and a machine file without settings: the command then names nothing of this machine but the tests' own directory)
    env.update(PYTHONPATH=T.REPO, PYTHONDONTWRITEBYTECODE="1", HOME=d, DFB_MACHINE=os.path.join(d, "machine.json"), DFB_LOCKS=os.path.join(d, "locks"), STAND_IN_SAW=saw)

    def dfb(*args, docker=stand_in):
        return subprocess.run([sys.executable, "-m", "dfbench", *args], capture_output=True, text=True, timeout=120, cwd=d, stdin=subprocess.DEVNULL, env=dict(env, DFB_DOCKER=docker))

    r = dfb("--docker", "agents", "baseline-extended", "-o", runs)
    assert (r.returncode, r.stdout) == (7, "what the container printed\n"), f"the exit code and the output are the docker command's own: {r.returncode}, {r.stdout!r}, {r.stderr[-1500:]}"
    with open(saw) as f:
        words = f.read().split("\n")[:-1]
    assert words[0] == "run" and words[-3:] == [f"dream-folding-bench:{__version__}", "agents", "baseline-extended"], words
    assert "-o" not in words and f"{runs}:/runs" in words, "the runs directory the command names is /runs in the container"
    assert words[words.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    printed = dfb("docker-command", "-o", runs, "--", "agents", "baseline-extended")
    assert printed.returncode == 0 and shlex.split(printed.stdout) == [stand_in] + words, "`dfb docker-command` prints the command that `dfb --docker` starts"
    # no such program: one sentence that says what to do, and the code of a mistake
    r = dfb("--docker", "agents", docker=os.path.join(d, "bin", "no-docker-here"))
    assert r.returncode == 1 and r.stderr.strip().startswith(f"cannot start {d}/bin/no-docker-here: "), r.stderr
    assert "DFB_DOCKER names the command" in r.stderr and "Traceback" not in r.stderr, r.stderr


def test_a_job_file_says_whether_its_runs_need_this_machines_docker():
    """`dfb --docker run -c FILE` gives the benchmark's container this machine's Docker only where a run of the file starts its
    sessions in containers of their own: by a table's `isolation`, else that of [defaults], else the machine's setting."""
    from dfbench import docker as D
    d = T.scratch("untested_job_files")
    run = '[[runs]]\nagent = "baseline-extended"\nmodel = "none"\n'
    one = write(os.path.join(d, "one.toml"), run + 'isolation = "container"\n\n' + run)                    # one of its runs says so
    every = write(os.path.join(d, "every.toml"), '[defaults]\nisolation = "container"\n\n' + run)          # all of them, by [defaults]
    both = write(os.path.join(d, "both.toml"), run + 'isolation = ["sandbox", "container"]\n')             # a list: one run per way
    silent = write(os.path.join(d, "silent.toml"), run)                                                    # says nothing: the machine's setting
    other = write(os.path.join(d, "other.toml"), '[defaults]\nisolation = "container"\n\n' + run + 'isolation = "sandbox"\n')      # a table goes before [defaults]
    keep = D.C.ISOLATION
    try:
        D.C.ISOLATION = "sandbox"
        assert [D.containers(["run", "-c", f]) for f in (one, every, both, silent, other)] == [True, True, True, False, False]
        assert D.containers(["run", f"--config={one}"]) and D.containers(["run", f"-c{one}"]) and D.containers(["doctor", "-c", silent, "-c", every])
        assert not D.containers(["run", "-c", one, "--isolation", "sandbox"]) and D.containers(["run", "-c", silent, "--isolation=container"]), "the command line goes before the file"
        assert not D.containers(["leaderboard", "-c", one]) and not D.containers(["publish", "r1", "--isolation", "container"]), "a command that starts no session needs no Docker"
        # a file that is not there or cannot be read says nothing here: the command itself reports it
        assert D._job_file_asks(os.path.join(d, "not-there.toml"), "container") is False and D._job_file_asks(write(os.path.join(d, "broken.toml"), "[[runs"), "container") is False
        D.C.ISOLATION = "container"
        assert D.containers(["run", "-c", silent]) and not D.containers(["run", "-c", other]) and D.containers(["run", "-a", "baseline-extended", "-m", "none"])
    finally:
        D.C.ISOLATION = keep


# ------------------------------------------------------------------------------------------------ the proxy of a session that holds its own key
# The proxy with the one thing changed that a test needs: the host it is asked for stands on this machine (the port of the
# test's own server), so nothing is asked of the network. What it is asked for is printed.
PROXY = r'''
import asyncio, runpy, sys
port, program = int(sys.argv[1]), sys.argv[2]
connect = asyncio.open_connection


def here(host, asked, *a, **k):
    print(f"UPSTREAM {host} {asked}", flush=True)
    return connect("127.0.0.1", port, *a, **k)


asyncio.open_connection = here
sys.argv = [program] + sys.argv[3:]
runpy.run_path(program, run_name="__main__")
'''


class Upper(socketserver.BaseRequestHandler):
    """Stands for a model provider: answers every piece it is sent in capital letters."""

    def handle(self):
        while True:
            data = self.request.recv(65536)
            if not data:
                return
            self.request.sendall(data.upper())


def test_the_proxy_passes_bytes_both_ways_to_a_host_of_its_list_and_refuses_the_rest():
    d = T.scratch("untested_proxy")
    driver, port_file, log = write(os.path.join(d, "driver.py"), PROXY), os.path.join(d, "port"), os.path.join(d, "network.log")
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Upper) as upstream:
        upstream.daemon_threads = True
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        proxy = subprocess.Popen([sys.executable, driver, str(upstream.server_address[1]), os.path.join(C.PACKAGE, "sandbox", "proxy.py"), "--port-file", port_file,
                                  "--allow", "models.example.org, api.example.net", "--log", log], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            wait_for(lambda: os.path.isfile(port_file) and os.path.getsize(port_file) > 0, 30, "the proxy to listen")
            with open(port_file) as f:
                port = int(f.read())

            def ask(target, method="CONNECT"):
                """-> (the first line of the proxy's answer, the connection)."""
                s = socket.create_connection(("127.0.0.1", port), timeout=30)
                s.sendall(f"{method} {target} HTTP/1.1\r\nHost: {target}\r\n\r\n".encode())
                head = b""
                while b"\r\n\r\n" not in head:
                    more = s.recv(4096)
                    if not more:
                        break
                    head += more
                return head.split(b"\r\n", 1)[0].decode(), s

            def logged():
                try:
                    with open(log) as f:
                        return [x.split(" ", 1)[1].rstrip("\n") for x in f]             # without the time of day
                except OSError:
                    return []

            # a host of the list, and a host below one: the connection is made, and what is sent comes back from the other side
            for target, pieces in (("models.example.org:443", [b"hello, "]), ("eu.api.EXAMPLE.net:443", [b"one piece, ", b"x" * 200000, b" and the last"])):
                line, s = ask(target)
                assert line == "HTTP/1.1 200 Connection established", line
                for piece in pieces:
                    s.sendall(piece)
                    back = b""
                    while len(back) < len(piece):
                        got = s.recv(65536)
                        assert got, f"the connection ended after {len(back)} of {len(piece)} bytes"
                        back += got
                    assert back == piece.upper()
                s.close()
                n = 2 * sum(len(p) for p in pieces)
                wait_for(lambda: any(x.endswith(f"s CONNECT {target} {n} bytes") for x in logged()), 30, f"the log to name the {n} bytes that passed to {target}: {logged()}")
            # everything else is refused, and said in the log: a host that is not on the list (one that only ends like one, the
            # domain above one), another port, another method
            for method, target in (("CONNECT", "evilmodels.example.org:443"), ("CONNECT", "example.org:443"), ("CONNECT", "models.example.org:80"),
                                   ("CONNECT", "models.example.org.elsewhere.test:443"), ("GET", "models.example.org:443"), ("POST", "http://models.example.org/v1/messages")):
                line, s = ask(target, method)
                assert line == "HTTP/1.1 403 Forbidden", (method, target, line)
                assert s.recv(4096) == b"", "the connection is closed after the refusal"
                s.close()
                assert f"REFUSED {method} {target}" in logged(), logged()
        finally:
            proxy.kill()
            out = proxy.communicate(timeout=30)[0]
    assert [x for x in out.splitlines() if x.startswith("UPSTREAM")] == ["UPSTREAM models.example.org 443", "UPSTREAM eu.api.example.net 443"], \
        f"the proxy asked for these hosts, each at port 443, and for no other: {out[-1500:]}"


# ------------------------------------------------------------------------------------------------ the scripts that build a dataset
def official(seq, residues=None, chain="A", first=1):
    """A structure file as the organisers give one: the residues of `seq` (default: all; else the numbers named) as one chain."""
    lines = T.pdb(seq, None, [first + i for i in range(len(seq))], T.REFERENCE_ATOMS).splitlines(True)
    return "".join(x[:21] + chain + x[22:] for x in lines if residues is None or int(x[22:26]) in residues)


def entry(path, *chains):
    """A made-up entry of the PDB, as the file the builds download (mmCIF, compressed). chains: (the name its authors gave
    the chain, its entity, the sequence of the entity, the places of that sequence that have coordinates, the number its
    authors gave the first place)."""
    from dfbench.scoring.pdbio import ONE2THREE
    rows, atoms = [], []
    for name, entity, seq, there, first in chains:
        rows += [f"{entity} {i + 1} {ONE2THREE[x]} n" for i, x in enumerate(seq)]
        ca = T.chain(len(seq))
        for i in there:
            for atom, by in T.REFERENCE_ATOMS:
                x, y, z = (ca[i - 1][k] + by[k] for k in range(3))
                atoms.append(f"ATOM {len(atoms) + 1} {atom[0]} {atom} . {ONE2THREE[seq[i - 1]]} {name} {entity} {i} ? {x:.3f} {y:.3f} {z:.3f} 1.00 20.00 {first + i - 1} {name} 1")
    text = ("data_MADE\n#\nloop_\n" + "".join(f"_entity_poly_seq.{c}\n" for c in ("entity_id", "num", "mon_id", "hetero")) + "\n".join(rows) + "\n#\nloop_\n"
            + "".join(f"_atom_site.{c}\n" for c in COLUMNS) + "\n".join(atoms) + "\n#\n")
    # (a file of fewer than 1000 bytes is taken for a download that failed, and asked for again: lines of no meaning make it longer)
    k = 0
    while True:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with gzip.open(path, "wt") as f:
            f.write("".join(f"# {hashlib.sha256(str(i).encode()).hexdigest()}\n" for i in range(k)) + text)
        if os.path.getsize(path) >= 1000:
            return path
        k += 10


def table(header, rows):
    """A page of the organisers' evaluation units, as their site gives it: the day a target was released stands in a comment,
    and so does a column the page no longer shows (given here as the comment itself)."""
    def cell(c):
        c = str(c)
        return c if c.startswith("<!--") else f"<!---td>{c}</td--->" if re.fullmatch(r"20\d\d-\d\d-\d\d", c) else f"<td>{c}</td>"
    return "<html><table>\n<tr><th>" + "</th><th>".join(header) + "</th></tr>\n" + "".join("<tr>" + "".join(map(cell, row)) + "</tr>\n" for row in rows) + "</table></html>\n"


def results(path, unit, np):
    """A result table of the organisers for one unit, with the columns the builds read: three groups (005 a server, by the `s`
    of its number), the first models of all three and a second one of the first; one group has no values."""
    target, d = unit.split("-")
    write(path, f"#   GR#   Model   NP   GDT_TS   GDT_HA   RMS_CA\n1  005s  {target}TS005_1-{d}  {np}  71.20  52.10  3.40\n2  092  {target}TS092_1-{d}  {np - 2}  60.00  41.00  5.10\n"
                f"3  183  {target}TS183_1-{d}  N/A  N/A  N/A  N/A\n4  005s  {target}TS005_2-{d}  {np}  99.00  98.00  0.10\n")


def a_build(d, name):
    """A copy of the build scripts of a dataset in a made-up repository (they write beside themselves: the set, its
    references), and a `curl` that fetches nothing and notes what it was asked for. -> (the dataset's directory there,
    how a script of it is run: run(script, *arguments) -> (exit code, what it printed, what it wrote to the error stream),
    the file of what curl was asked for)."""
    root = os.path.join(d, "repository")
    there = os.path.join(root, "datasets", name)
    shutil.copytree(os.path.join(T.REPO, "datasets", name, "build"), os.path.join(there, "build"), ignore=shutil.ignore_patterns("__pycache__"))
    os.symlink(os.path.join(T.REPO, "dfbench"), os.path.join(root, "dfbench"))        # the readers of structure files, which the scripts load from the repository
    asked = os.path.join(d, "asked_of_the_network.txt")
    os.chmod(write(os.path.join(d, "bin", "curl"), f"#!/bin/sh\necho \"$@\" >> {shlex.quote(asked)}\nexit 22\n"), 0o755)
    env = dict(os.environ, PATH=os.path.join(d, "bin") + os.pathsep + os.environ.get("PATH", ""), PYTHONDONTWRITEBYTECODE="1")

    def run(script, *args):
        r = subprocess.run([sys.executable, os.path.join(there, "build", script), *map(str, args)], capture_output=True, text=True, timeout=300, cwd=d, env=env)
        return r.returncode, r.stdout, r.stderr

    return there, run, asked


def reference(path):
    """-> (the residue numbers of a reference file, its residues as letters, its remarks)."""
    from dfbench.scoring.pdbio import THREE2ONE, read_pdb
    res = read_pdb(path)
    with open(path) as f:
        remarks = [x[7:].rstrip("\n") for x in f if x.startswith("REMARK ")]
    assert all(r["chain"] == " " and {"N", "CA", "C", "O"} <= {a[0] for a in r["atoms"]} for r in res), path
    return [r["resnum"] for r in res], "".join(THREE2ONE[r["resname"]] for r in res), remarks


def another(letter):
    return "W" if letter != "W" else "A"


def test_the_casp12_set_is_built_from_the_organisers_files_and_says_what_it_leaves_out():
    needs_numpy()
    from dfbench import datasets
    d = T.scratch("untested_build_casp12")
    there, run, asked = a_build(d, "casp12")
    raw = os.path.join(d, "raw")
    # thirteen made-up targets: one for every way a unit gets its reference, and one for every reason to leave a unit out
    seq = {k: T.sequence(900 + k, n) for k, n in ((1, 50), (2, 60), (3, 45), (4, 40), (5, 40), (6, 40), (7, 40), (8, 50), (9, 40), (10, 40), (11, 40), (12, 40), (13, 40))}
    other = T.sequence(990, 60)
    units = [(1, "D1", "1-50", "TBM", "2016-05-04", "-"), (2, "D1", "1-30", "FM", "2016-05-05", "-"), (2, "D2", "31-60", "FM/TBM", "2016-05-05", "-"),
             (3, "D1", "3-45", "TBM", "2016-05-05", "5abc"), (4, "D1", "1-40", "FM", "2016-05-06", "-"), (5, "D1", "1-40", "FM", "2016-05-06", "-"),
             (6, "D1", "1-40", "FM", "2016-05-06", "-"), (7, "D1", "1-40", "FM", "2016-05-06", "-"), (8, "D1", "1-50", "TBM", "2016-05-06", "-"),
             (9, "D1", "1-40", "TBM", "2016-05-06", "-"), (10, "D1", "1-40", "TBM", "2016-05-06", "8bad"), (11, "D1", "1-40", "FM", "2016-05-06", "-"),
             (12, "D1", "1-40", "FM", "2016-05-06", "-"), (13, "D1", "1-40", "FM", "2016-05-06", "9zzz")]
    write(raw + "/domains_summary.html", table(["#", "Target", "Length", "Domains", "Length", "Class", "Released", "PDB"],
                                               [(i + 1, f"T09{k:02d}", len(seq[k]), f"T09{k:02d}-{u}: {r}", 0, cls, day, pdb) for i, (k, u, r, cls, day, pdb) in enumerate(units)]))
    write(raw + "/casp12.seq.txt", "".join(f">T09{k:02d} made-up protein {k}, {len(s)} residues\n{s[:25]}\n{s[25:]}\n" for k, s in seq.items() if k != 11))
    days = {k: day for k, _, _, _, day, _ in units}
    write(raw + "/targetlist.csv", "Target;Type;Length;Oligo;Entry;Server;Human;QA;Cancelled;Description\n" + "".join(
        f"T09{k:02d};All groups;{len(s)};A1;{days[k]};x;x;x;{'on 2016-06-01' if k == 5 else '-'};made-up protein {k}\n" for k, s in seq.items()))
    for unit, np in (("T0901-D1", 50), ("T0902-D1", 30), ("T0902-D2", 28), ("T0903-D1", 41), ("T0904-D1", 40), ("T0905-D1", 40), ("T0907-D1", 40), ("T0908-D1", 50),
                     ("T0909-D1", 40), ("T0910-D1", 40), ("T0911-D1", 40), ("T0912-D1", 40), ("T0913-D1", 40)):
        results(f"{raw}/summary/{unit}.txt", unit, np)
    write(raw + "/dom/T0901-D1.pdb", official(seq[1]))                                           # 1: the organisers' file of the unit
    # 2: their file of the whole target, in which the chain is to be found
    write(raw + "/t0/T0902.pdb", official(other, chain="A") + official(seq[2], set(range(1, 59)), "B") + official(seq[2], set(range(1, 41)), "C"))
    # 3: the entry they name, with a tag of four residues before the sequence and two residues without coordinates
    entry(raw + "/pdb/5abc.cif.gz", ("L", "2", other[:30], range(1, 31), 1), ("H", "1", "GSHM" + seq[3], [i for i in range(5, 50) if i not in (20, 21)], 201))
    # 4: an entry found by its sequence, one residue of another kind
    entry(raw + "/pdb/6xyz.cif.gz", ("A", "1", seq[4][:9] + another(seq[4][9]) + seq[4][10:], range(1, 41), 1))
    write(raw + "/seqsearch.json", json.dumps({"T0904": [["6xyz", 0.97], ["7low", 0.5]]}))
    write(raw + "/dom/T0908-D1.pdb", official(seq[8], set(range(1, 31))))                         # 8: 30 of the 50 residues that were evaluated
    write(raw + "/dom/T0909-D1.pdb", official(other[:40]))                                       # 9: the residues of another protein
    entry(raw + "/pdb/8bad.cif.gz", ("A", "1", other[:40], range(1, 41), 1))                     # 10: the entry named holds another protein
    write(there + "/exclude.txt", "# target\twhy\nT0912\ta toxin\tdecided by hand\n")              # 12: left out by decision
    write(there + "/references/T0999-D1.pdb", "END\n")                                           # of a unit that is not in the set (any more)
    code, out, err = run("build_set.py", "--raw", raw, "--write-set")
    # the one thing that was not there is asked of the PDB once, by its address (here: of a curl that fetches nothing), and a download that fails ends the
    # build before it writes or removes anything (it went on, and wrote the set without the units of that entry: tests/test_scripts.py)
    with open(asked) as f:
        assert [x.split()[-1] for x in f] == ["https://files.rcsb.org/download/9ZZZ.cif.gz"] and "ERR T0913-D1 9zzz" in out, out
    assert code == 1 and "T0913-D1  9zzz  could not be fetched" in err and sorted(os.listdir(there)) == ["build", "exclude.txt", "references"], out + err
    assert os.listdir(there + "/references") == ["T0999-D1.pdb"]
    entry(raw + "/pdb/9zzz.cif.gz", ("A", "1", other[:40], range(1, 41), 1))                     # 13: with its entry, which holds another protein
    code, out, err = run("build_set.py", "--raw", raw, "--write-set")
    assert code == 0 and "targets 4 units 5" in out and "dropped units 9" in out, out + err
    made = T.read_json(there + "/set.json")
    assert (made["format"], made["name"]) == (1, "casp12") and [t["target"] for t in made["targets"]] == ["T0901", "T0902", "T0903", "T0904"]
    for t in made["targets"]:
        k = int(t["target"][3:])
        assert (t["sequence"], t["length"], t["numbering"], t["release_date"]) == (seq[k], len(seq[k]), list(range(1, len(seq[k]) + 1)), days[k]), t["target"]
    got = {u["unit"]: (u["ranges"], u["residues"], u["source"], u["pdb"], u["difficulty"], u["reference"]) for t in made["targets"] for u in t["units"]}
    assert got == {"T0901-D1": ([[1, 50]], 50, "casp_domain", None, "TBM", "references/T0901-D1.pdb"),
                   "T0902-D1": ([[1, 30]], 30, "casp_target_trimmed", None, "FM", "references/T0902-D1.pdb"),
                   "T0902-D2": ([[31, 60]], 28, "casp_target_trimmed", None, "FM/TBM", "references/T0902-D2.pdb"),
                   "T0903-D1": ([[3, 45]], 41, "pdb_renumbered", "5abc", "TBM", "references/T0903-D1.pdb"),
                   "T0904-D1": ([[1, 40]], 40, "pdb_seqsearch", "6xyz", "FM", "references/T0904-D1.pdb")}, got
    # the references: numbered along the target's sequence whatever numbers the file had, only the residues of the unit
    assert sorted(os.listdir(there + "/references")) == sorted(u + ".pdb" for u in got), "a reference of a unit that is not in the set does not stay"
    numbers, letters, remarks = reference(there + "/references/T0902-D2.pdb")
    assert numbers == list(range(31, 59)) and letters == seq[2][30:58]
    assert remarks == ["CASP12 T0902 evaluation unit T0902-D2 ranges 31-60", "source: casp_target_trimmed (T0902.pdb chain B)"]
    numbers, letters, remarks = reference(there + "/references/T0903-D1.pdb")
    kept = [n for n in range(3, 46) if n not in (16, 17)]
    assert numbers == kept and letters == "".join(seq[3][n - 1] for n in kept), "the entry's chain H, its residues renumbered: the tag of four residues before the sequence is gone"
    assert remarks[1] == "source: pdb_renumbered (5abc chain H (SEQRES identity to target 1.000))", remarks
    numbers, letters, remarks = reference(there + "/references/T0904-D1.pdb")
    assert numbers == list(range(1, 41)) and letters == seq[4][:9] + another(seq[4][9]) + seq[4][10:]
    assert "6xyz chain A (found by sequence search; SEQRES identity to target 0.975" in remarks[1]
    by = {m["unit"]: m for m in T.read_json(there + "/manifest.json")}
    assert sorted(by) == sorted(got) and (by["T0903-D1"]["n_ref_residues"], by["T0903-D1"]["casp_published_NP"], by["T0903-D1"]["ref_seq_identity"]) == (41, 41, 1.0)
    assert by["T0904-D1"]["ref_seq_identity"] == 0.975 and by["T0902-D1"]["ref_source_detail"] == "T0902.pdb chain B" and by["T0901-D1"]["ref_source_detail"] == "T0901-D1.pdb"
    why = {x["unit"]: x["reason"] for x in T.read_json(there + "/dropped_units.json")}
    assert why == {"T0905-D1": "target cancelled by the organisers",
                   "T0906-D1": "no result table of the organisers for this unit",
                   "T0907-D1": "no public experimental coordinates: not in the organisers' target archive, no PDB entry named by the assessors, none found by sequence search",
                   "T0908-D1": "available coordinates cover only 30 residues of the 50 the organisers evaluated (NP)",
                   "T0909-D1": why.get("T0909-D1"),
                   "T0910-D1": "listed PDB entry could not be mapped to the target sequence",
                   "T0911-D1": "no target sequence in the official sequence file",
                   "T0912-D1": "left out by decision (exclude.txt): a toxin / decided by hand",
                   "T0913-D1": "listed PDB entry could not be mapped to the target sequence"}, why
    assert why["T0909-D1"].startswith("reference residues do not match the target sequence (identity 0.") and why["T0909-D1"].endswith(" over 40 residues)"), why["T0909-D1"]
    with open(there + "/release_dates.txt") as f:
        assert f.read() == "2016-05-04\n2016-05-05\n2016-05-06\n"
    # what was built is a dataset the benchmark reads
    recs = datasets.load(there)
    assert [r["target"] for r in recs] == ["T0901", "T0902", "T0903", "T0904"] and sum(len(r["units"]) for r in recs) == 5 and not datasets.missing_references(there)
    # the organisers' published results on those units, in the layout the tables read reference predictors from: the first
    # model of every group, a server told by its number, what was not published as null
    write(raw + "/groups.html", "<table><tr><td>005</td><td>A-Server</td></tr>\n<tr><td>A Human Group</td><td>092</td></tr>\n<tr><th>no group</th></tr></table>\n")
    code, out, err = run("public_results.py", "--raw", raw)
    assert code == 0 and out.startswith("3 groups (1 servers), 13 units tabled, 5 in the set; 1 servers with a first model for every unit of the set\n") and "005  A-Server" in out, out + err
    public = T.read_json(there + "/casp12_public.json")
    assert public["columns"] == ["gdt_ts", "tm", "lddt", "gdt_ha", "rms_ca", "np"] and public["units"] == sorted(got) and len(public["all_units"]) == 13
    assert {c: (g["name"], g["kind"], len(g["units"])) for c, g in public["groups"].items()} == \
        {"005": ("A-Server", "server", 13), "092": ("A Human Group", "human", 13), "183": ("?", "human", 13)}
    assert public["groups"]["005"]["units"]["T0903-D1"] == [71.2, None, None, 52.1, 3.4, 41.0] and public["groups"]["092"]["units"]["T0903-D1"][5] == 39.0
    assert public["groups"]["183"]["units"]["T0903-D1"] == [None] * 6, "a group without values on a unit: nothing, not zero"


def test_the_casp16_references_are_built_from_the_organisers_files_of_two_seasons():
    needs_numpy()
    d = T.scratch("untested_build_casp16")
    there, run, asked = a_build(d, "casp16")
    raw, out_dir = os.path.join(d, "raw"), os.path.join(d, "built")
    seq = {name: T.sequence(700 + k, n) for k, (name, n) in enumerate((("T1104", 50), ("T1105", 60), ("T1106", 40), ("T1201", 50), ("T1202", 45), ("T1203", 45), ("T1175", 40),
                                                                       ("T1228v1", 40), ("T1204", 40), ("T1205", 40), ("T1206", 50)))}
    other = T.sequence(790, 60)
    # the earlier season's page has a column more (the kind of target); the later one has it in a comment
    write(raw + "/casp15_domains_summary.html", table(["#", "Target", "Length", "Type", "Domains", "Length", "Class", "Released", "PDB"], [
        (1, "T1104", 50, "All groups", "T1104-D1: 1-50", 50, "TBM-easy", "2022-05-02", "-"), (2, "T1105", 60, "All groups", "T1105-D1: 1-25", 25, "FM", "2022-05-03", "-"),
        (3, "T1105", 60, "All groups", "T1105-D2: 26-40,45-60", 31, "FM/TBM", "2022-05-03", "-"), (4, "T1106", 40, "All groups", "T1106-D1: 1-40", 40, "not evaluated", "2022-05-04", "-")]))
    write(raw + "/casp16_domains_summary.html", table(["#", "Target", "Length", "Domains", "Length", "Class", "Released", "PDB"], [
        (i + 1, t, n, "<!--td>All groups</td-->", f"{t}-D1: {r}", n, cls, "2024-05-01", pdb) for i, (t, n, r, cls, pdb) in enumerate((
            ("T1201", 50, "1-50", "TBM-easy", "-"), ("T1202", 45, "6-45", "TBM-hard", "-"), ("T1203", 45, "1-45", "FM", "9abc"), ("T1175", 40, "1-40", "FM", "-"),
            ("T1228v2", 40, "1-40", "FM/TBM", "-"), ("T1204", 40, "1-40", "FM", "-"), ("T1205", 40, "1-40", "FM", "9bad"), ("T1206", 50, "1-50", "TBM-easy", "-"),
            ("T1207", 40, "1-40", "FM", "-")))]))
    write(raw + "/casp15.seq.txt", "".join(f">{t} made-up\n{s}\n" for t, s in seq.items() if t.startswith("T11") and t != "T1175"))
    write(raw + "/casp16.T1.seq.txt", "".join(f">{t} made-up\n{s}\n" for t, s in seq.items() if t.startswith("T12") or t == "T1175"))
    results(raw + "/x_regular/T1105-D2.txt", "T1105-D2", 31)
    write(raw + "/CASP16_prot_domains.scores.csv", "#     Model      NP\n1  T1206TS005_1-D1   50\n2  T1203TS005_1-D1   43\n")
    write(raw + "/x_casp15/T1104-D1.pdb", official(seq["T1104"]))                                 # the organisers' file of the unit
    # their file of a complex, the target one of its chains; a file of a variant of it is looked at only after it
    write(raw + "/c15oligo/T1105o.pdb", official(other, chain="A") + official(seq["T1105"], chain="B"))
    write(raw + "/c15oligo/T1105v1o.pdb", official(seq["T1105"], set(range(1, 21)), "A"))
    write(raw + "/c16dom/T1201-D1.pdb", official(seq["T1201"]))
    write(raw + "/c16dom/T1228v2-D1.pdb", official(seq["T1228v1"]))                               # a second form of a target whose sequence is listed once, under the first
    write(raw + "/c16dom/T1206-D1.pdb", official(seq["T1206"], set(range(1, 31))))                # 30 of the 50 residues that were evaluated
    write(raw + "/c16mono/Targets_processed/T1202.pdb", official(seq["T1202"]))                   # their file of the whole target
    # the entry they name: a tag of ten residues before the sequence, two residues without coordinates
    entry(raw + "/pdb/9abc.cif.gz", ("A", "1", other[:35], range(1, 36), 1), ("B", "2", "MGSSHHHHHH" + seq["T1203"], range(13, 56), -5))
    entry(raw + "/pdb/9p6d.cif.gz", ("A", "1", seq["T1175"], range(1, 41), 1))                    # the entry the script itself names for this target
    entry(raw + "/pdb/9bad.cif.gz", ("A", "1", other[:40], range(1, 41), 1))                      # the entry named holds another protein
    write(there + "/set.json", json.dumps(dict(format=1, name="made-up", targets=[
        dict(target=t, units=[dict(unit=f"{t}-D1", reference=f"references/{t}-D1.pdb")]) for t in ("T1201", "T1203")])))
    code, out, err = run("build_refs.py", "--raw", raw, "--out", out_dir)
    assert code == 0 and f"2 references of the set written to {there}/references" in out and not os.path.exists(asked), out + err
    by = {m["unit"]: m for m in T.read_json(out_dir + "/manifest.json")}
    assert {u: (m["edition"], m["ref_source"], m["n_ref_residues"], m["ref_source_detail"]) for u, m in by.items()} == {
        "T1104-D1": ("CASP15", "casp_domain", 50, "T1104-D1.pdb"),
        "T1105-D1": ("CASP15", "casp_target_trimmed", 25, "T1105o.pdb chain B"),
        "T1105-D2": ("CASP15", "casp_target_trimmed", 31, "T1105o.pdb chain B"),
        "T1201-D1": ("CASP16", "casp_domain", 50, "T1201-D1.pdb"),
        "T1202-D1": ("CASP16", "casp_target_trimmed", 40, "T1202.pdb chain A"),
        "T1203-D1": ("CASP16", "pdb_renumbered", 43, "9abc chain B (SEQRES identity to target 1.000)"),
        "T1175-D1": ("CASP16", "pdb_seqsearch", 40, "9p6d chain A (SEQRES identity to target 1.000)"),
        "T1228v2-D1": ("CASP16", "casp_domain", 40, "T1228v2-D1.pdb")}, by
    assert (by["T1105-D2"]["ranges"], by["T1105-D2"]["domain_sequence"], by["T1105-D2"]["casp_published_NP"]) == ([[26, 40], [45, 60]], seq["T1105"][25:40] + seq["T1105"][44:60], 31)
    assert (by["T1104-D1"]["type"], by["T1201-D1"]["type"], by["T1203-D1"]["release_date"], by["T1228v2-D1"]["target_sequence"]) == ("All groups", None, "2024-05-01", seq["T1228v1"])
    why = {x["unit"]: x["reason"] for x in T.read_json(out_dir + "/dropped_units.json")}
    assert why == {"T1106-D1": 'classified "not evaluated" by assessors',
                   "T1204-D1": "no public experimental coordinates found (not in public CASP target archives; no released PDB id listed by assessors)",
                   "T1205-D1": "listed PDB entry could not be mapped to target sequence",
                   "T1206-D1": "available coordinates cover only 30 residues vs 50 used by CASP (published NP); reference not representative",
                   "T1207-D1": "no target sequence in official sequence file"}, why
    numbers, letters, remarks = reference(out_dir + "/ref/T1105-D2.pdb")
    assert numbers == list(range(26, 41)) + list(range(45, 61)) and letters == by["T1105-D2"]["domain_sequence"] and remarks[0] == "CASP15 T1105 evaluation unit T1105-D2 ranges 26-40,45-60"
    numbers, letters, remarks = reference(out_dir + "/ref/T1203-D1.pdb")
    assert numbers == list(range(3, 46)) and letters == seq["T1203"][2:], "the tag of ten residues before the sequence is gone, and the numbers are the target's"
    # the references of this dataset's own set are put where its set.json names them; a unit of the set without one ends the script
    assert sorted(os.listdir(there + "/references")) == ["T1201-D1.pdb", "T1203-D1.pdb"]
    with open(there + "/references/T1203-D1.pdb") as f, open(out_dir + "/ref/T1203-D1.pdb") as g:
        assert f.read() == g.read()
    write(there + "/set.json", json.dumps(dict(format=1, name="made-up", targets=[dict(target="T1204", units=[dict(unit="T1204-D1", reference="references/T1204-D1.pdb")])])))
    code, out, err = run("build_refs.py", "--raw", raw, "--out", out_dir)
    assert code == 1 and err.strip() == "no reference was built for 1 units of set.json: T1204-D1", out + err


if __name__ == "__main__":
    T.main(globals())
