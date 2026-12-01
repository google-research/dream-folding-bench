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
"""The files the images are built from agree with each other and with the rest of the repository. Needs no Docker.

    python docker/test_docker_files.py [WORD ...]        or        python -m pytest docker/test_docker_files.py

What the images built from these files do is checked by docker/check_image.sh (it needs Docker and the images). Here:
the versions the Dockerfile installs are the ones the agent descriptions were tested with and the ones VERSIONS.md and
the record docker/versions.txt name; the build context holds no run, no reference structure and no machine settings,
nor anything else a person or a machine puts into a checkout, and .dockerignore names the same things; the viewer is a
file to read in the images, as in the published runs; the documents say that docker/build.sh is the way to build, and
what a plain `docker build` lacks;
the session image takes its tools and the agent descriptions from the repository's own files and nothing else of the
repository, and its lower layers are built the same whatever further agent programs are asked for; a further agent
program gets into the images by the install step beside its description, at the place the image's record names; the
docker client is in the benchmark's image alone; the image's machine file and the example machine file name only
settings the code reads, and the example changes nothing as it stands; the price list has the form the code reads.
"""
import fnmatch
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "tests"))
sys.path.insert(0, REPO)
import support as T  # noqa: E402


def read(*path):
    with open(os.path.join(REPO, *path)) as f:
        return f.read()


def arguments():
    """{name: default} of the build arguments of the Dockerfile."""
    return dict(re.findall(r"^ARG ([A-Z0-9_]+)=(\S*)", read("docker", "Dockerfile"), re.M))


def pins():
    """{package: version} of the session's Python."""
    return dict(line.split("==") for line in read("docker", "requirements-session.txt").split() if "==" in line)


def stages():
    """The stages of the Dockerfile in their order: {name: (what it is built on, [(instruction, the rest of its line)])}.
    Comments are left out and continued lines joined; the last stage, which has no name, is called "benchmark" here."""
    lines = [x for x in read("docker", "Dockerfile").split("\n") if not x.lstrip().startswith("#")]
    out, name = {}, None
    for line in re.sub(r"\\\n", " ", "\n".join(lines)).split("\n"):
        m = re.match(r"([A-Z]+)\s+(.*)$", line.strip())
        if not m:
            continue
        if m.group(1) == "FROM":
            base, _, name = m.group(2).partition(" AS ")
            name = name.strip() or "benchmark"
            assert name not in out, name
            out[name] = (base.strip(), [])
        elif name:
            out[name][1].append((m.group(1), m.group(2).strip()))
    return out


def copies(stage):
    """What a stage copies: [(the stage it copies from, or None for the files the builder is sent; [sources]; destination)]. ADD is counted too."""
    out = []
    for word, rest in stage[1]:
        if word in ("COPY", "ADD"):
            words = rest.split()
            source = next((w[len("--from="):] for w in words if w.startswith("--from=")), None)
            words = [w for w in words if not w.startswith("--")]
            out.append((source, words[:-1], words[-1]))
    return out


def probe(name):
    """A program of docker/probe/session, loaded as a module (they are run as programs: one inside the image, one beside the checkout)."""
    spec = importlib.util.spec_from_file_location("probe_" + name, os.path.join(HERE, "probe", "session", name + ".py"))
    module = importlib.util.module_from_spec(spec)
    keep, sys.dont_write_bytecode = sys.dont_write_bytecode, True       # (no cache directory beside programs that nothing else imports)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = keep
    return module


PUBLISHED_AGENTS = ("claude-code", "gemini-cli", "codex")               # the agent programs of the published results: the ones the image installs


def settings_read():
    """Every setting the code takes from the machine file or the environment through config._p, with the datasets' own and
    the places of the published agents' programs (every agent has such a setting, HARNESS_<NAME>; these three are named)."""
    src = "".join(open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(os.path.join(REPO, "dfbench")) for f in fs if f.endswith(".py"))
    names = set(re.findall(r'_p\("([A-Z_0-9]+)"', src)) - {"HARNESS_"} | {"providers"}
    for ds in os.listdir(os.path.join(REPO, "datasets")):
        p = os.path.join(REPO, "datasets", ds, "dataset.json")
        if os.path.isfile(p):
            d = json.load(open(p))
            names |= {x["key"] for x in d.get("seqdb", [])} | {d.get("pdb_views", "PDB_VIEWS")}
    return names | {"HARNESS_" + a.upper().replace("-", "_") for a in PUBLISHED_AGENTS}


def install_steps():
    """{agent: the text of its install step} of every description that brings its program into the images (agents/<name>/install.sh)."""
    out = {}
    for name in sorted(os.listdir(os.path.join(REPO, "agents"))):
        if os.path.isfile(os.path.join(REPO, "agents", name, "install.sh")):
            out[name] = read("agents", name, "install.sh")
    return out


def harness(name):
    return "HARNESS_" + name.upper().replace("-", "_")


def test_the_image_installs_the_versions_the_agent_descriptions_were_tested_with():
    args = arguments()
    assert all(os.path.isfile(os.path.join(REPO, "agents", a, "agent.json")) for a in PUBLISHED_AGENTS)
    for agent, arg, package in (("claude-code", "CLAUDE_CODE_VERSION", "@anthropic-ai/claude-code"), ("gemini-cli", "GEMINI_CLI_VERSION", "@google/gemini-cli"),
                                ("codex", "CODEX_VERSION", "@openai/codex")):
        a = json.loads(read("agents", agent, "agent.json"))
        assert a["version"] == args[arg], (agent, a["version"], args[arg])
        assert a["install"]["npm"] == package and package in read("docker", "Dockerfile"), agent
    assert re.fullmatch(r"[0-9a-f]{64}", args["CLAUDE_CODE_SHA256"]) and re.fullmatch(r"[0-9a-f]{64}", args["NODE_SHA256"])
    assert re.fullmatch(r"[0-9a-f]{64}", args["HHSUITE_SHA256"]) and re.fullmatch(r"[0-9a-f]{64}", args["MMSEQS_SHA256"]) and re.fullmatch(r"[0-9a-f]{40}", args["MMSEQS_COMMIT"])
    assert args["BASE"].startswith("ubuntu:24.04@sha256:")
    assert re.fullmatch(r"\d+\.\d+\.\d+", args["DOCKER_CLIENT_VERSION"]) and re.fullmatch(r"[0-9a-f]{64}", args["DOCKER_CLIENT_SHA256"])     # the docker client, by version and checksum
    assert args["DFB_AGENTS"] == "", "the images the defaults give hold the three agent programs of the published results and no other"


def test_versions_md_and_the_record_name_what_the_dockerfile_installs():
    args, text, record = arguments(), read("VERSIONS.md"), read("docker", "versions.txt")
    for name in ("CLAUDE_CODE_VERSION", "GEMINI_CLI_VERSION", "CODEX_VERSION", "NODE_VERSION", "OPENMM_VERSION", "MMSEQS_COMMIT", "CLAUDE_CODE_SHA256", "HHSUITE_SHA256",
                 "MMSEQS_SHA256", "NODE_SHA256"):
        assert args[name] in text, f"VERSIONS.md does not name {name} = {args[name]}"
    assert args["BASE"].split("@")[1] in text
    for name in ("CLAUDE_CODE_VERSION", "GEMINI_CLI_VERSION", "CODEX_VERSION", "NODE_VERSION", "OPENMM_VERSION", "MMSEQS_COMMIT", "CLAUDE_CODE_SHA256"):
        assert args[name] in record, f"docker/versions.txt does not name {name} = {args[name]}: build the image again with docker/build.sh --record"
    for package, version in pins().items():
        assert f"{package}=={version}" in record.split("[session packages]")[1].split("[physics evaluator]")[0], package
        assert re.search(rf"\b{re.escape(package)}\b[^|\n]*\|? ?{re.escape(version)}|{re.escape(package)} {re.escape(version)}", text), f"VERSIONS.md: {package} {version}"
    part = record.split("[neural-network libraries]")[1].split("[search tools]")[0]
    assert part.count("none") >= 4 and "weight or runtime files" in part, part                # no network library, by module and by file name
    # the tools of a session's container by name (their checksums are the commit's business), the descriptions without their files (the same), and
    # the session image: all of the above but the scorer and the docker client
    tools = [x for x in record.split("[session tools]")[1].split("[agent descriptions]")[0].split("\n")[1:] if x]
    assert tools == sorted(probe("probe").TOOL_FILES), tools
    told = record.split("[agent descriptions]")[1].split("[scorer]")[0].split("\n")
    assert "/opt/dfb/descriptions" in told[0] and not [x for x in told[1:] if x], f"the record names the place of the descriptions and none of their files: {told[:4]}"
    client = record.split("[docker client]")[1].split("[agent programs]")[0]
    assert f"Docker version {args['DOCKER_CLIENT_VERSION']}," in client and re.search(r"^[0-9a-f]{64}  /usr/local/bin/docker ", client, re.M), client
    programs = record.split("[agent programs]")[1].split("[node packages]")[0]
    assert "/opt/dfb/agents/extra" not in programs, "the record is of the images of the published results: no further agent program is in them"
    same, _, other = record.split("[session image]")[1].partition("different from above")
    assert all(name in same for name in ("session packages", "physics evaluator", "search tools", "session tools", "agent descriptions", "agent programs", "system packages")), same
    differs = re.findall(r"^different from above, ([a-z -]+):$", "different from above" + other, re.M)
    assert differs == ["scorer", "docker client"] and other.count("none: this image holds no") == 2, f"the session image differs in what it must not hold, and in nothing else: {other}"


def test_the_session_python_has_no_neural_network_package_by_its_list():
    banned = {"torch", "tensorflow", "jax", "flax", "keras", "transformers", "esm", "fair-esm", "onnx", "onnxruntime", "scikit-learn", "mlx", "tinygrad", "xgboost"}
    assert len(pins()) == 20 and not banned & {p.lower() for p in pins()}, pins()
    assert {"numpy", "scipy", "numba", "matplotlib", "pyhmmer"} <= set(pins())


def listed(script):
    """The files `build.sh --list-context` would send to the builder, as the script of a checkout says them."""
    for _ in range(3):                                                   # (again where a file of the checkout was written or removed while tar read it: the script stops then)
        r = subprocess.run([script, "--list-context"], capture_output=True, text=True, timeout=120, cwd="/")
        if r.returncode == 0:
            break
    assert r.returncode == 0, r.stderr[-1500:]
    return r.stdout.split("\n")


def test_the_build_context_holds_no_run_no_reference_and_no_machine_settings():
    files = listed(os.path.join(HERE, "build.sh"))
    for must in ("./dfb", "./docker/Dockerfile", "./docker/machine.docker.json", "./docker/requirements-session.txt", "./dfbench/scoring/tmscore/TMscore.cpp", "./datasets/casp16/set.json"):
        assert must in files, must
    bad = [f for f in files if re.search(r"/references/.|^\./runs/|^\./replays/|^\./nodes\.toml$|^\./data(/|$)|/exclude_proposed\.txt$|^\./machine\.json$|^\./\.git/|__pycache__|\.pyc$"
                                         r"|/scoring/bin/|\.pytest_cache", f)]
    assert not bad, bad[:5]
    # ... and what the builder is sent for all that is removed once more inside the build, in a stage that is not the image
    stage = " ".join(rest for word, rest in stages()["repository"][1] if word == "RUN")
    assert "rm -rf .git runs replays machine.json nodes.toml data docker/context" in stage and 'rm -rf "${d}references" "${d}exclude_proposed.txt"' in stage
    assert ("repository", ["/repo"], "/opt/dream-folding-bench") in copies(stages()["benchmark"])


# What the documents tell a person to put into a checkout, or what the code puts there (as tests/test_untested.py asks git
# about .gitignore): never the repository's, and never to reach an image ...
PUT_THERE = ("machine.json", "nodes.toml", "runs/a_run/run.json", "replays/a_run/index.html", "data/casp/raw12/targetlist.csv", "datasets/casp12/exclude_proposed.txt",
             "dfbench/scoring/bin/TMscore", "datasets/casp16/references/T1201-D1.pdb", "dfbench/__pycache__/config.cpython-311.pyc", "docker/stray.pyc",
             ".pytest_cache/README.md", "tests/.pytest_cache/README.md", ".git/HEAD")
# ... what is the repository's own although a part of its path is one of those names ...
OWN = ("docs/runs/a_page.md", "scripts/data/a_script.py", "tests/replays/a_test.py", "tests/jobs/a_test.py", "jobs/a_file.toml", "configs/nodes.toml", "docs/machine.json",
       "machine.example.json", "docker/machine.docker.json", "results/published/a_run/run.json", "datasets/casp12/exclude.txt", "datasets/casp12/set.json", ".gitignore",
       ".github/workflows/tests.yml", "datasets/README.md", "database/notes.md")
# ... and a file that takes the place of a download of the build (docker/Dockerfile): docker/build.sh sends it
IN_PLACE_OF_A_DOWNLOAD = "docker/context/node.tar.xz"


def ignored(path, patterns):
    """Does a .dockerignore with these lines keep a path of the checkout from the builder? Read by Docker's rules for the
    file: a line names a path from the top of the checkout, a slash at its end means nothing, `*` stands for any part of
    one name, `**` for any number of directories, and a line that names a directory names everything in it. (No line of
    the file begins with `!`; such exceptions are not read here.)"""
    def fits(pattern, parts):
        if not pattern:
            return not parts
        if pattern[0] == "**":
            return any(fits(pattern[1:], parts[k:]) for k in range(len(parts) + 1))
        return bool(parts) and fnmatch.fnmatchcase(parts[0], pattern[0]) and fits(pattern[1:], parts[1:])
    parts = path.split("/")
    return any(fits(p.rstrip("/").split("/"), parts[:k]) for p in patterns for k in range(1, len(parts) + 1))


def test_what_a_person_or_a_machine_puts_into_a_checkout_is_not_sent_to_the_builder():
    """docker/build.sh makes the files it sends to the builder itself; .dockerignore says the same to a plain `docker build`.
    Both left out `jobs`, a directory that nothing writes and that would be the repository's own, and the script still
    sent this machine's list of nodes, what the build scripts of a dataset download, and the list one of them proposes."""
    d = T.scratch("build_context_of_a_checkout")
    plain, linked = os.path.join(d, "plain"), os.path.join(d, "linked")
    for checkout in (plain, linked):                                     # made-up checkouts: the script itself, and the one file it reads
        for name in ("docker/build.sh", "dfbench/__init__.py"):
            os.makedirs(os.path.dirname(os.path.join(checkout, name)), exist_ok=True)
            shutil.copy(os.path.join(REPO, name), os.path.join(checkout, name))
    for name in PUT_THERE + OWN + (IN_PLACE_OF_A_DOWNLOAD,):
        os.makedirs(os.path.dirname(os.path.join(plain, name)), exist_ok=True)
        with open(os.path.join(plain, name), "w") as f:
            f.write("made-up\n")
    sent = sorted(x[2:] for x in listed(os.path.join(plain, "docker", "build.sh")) if x and not x.endswith("/"))
    assert sent == sorted(OWN + (IN_PLACE_OF_A_DOWNLOAD, "docker/build.sh", "dfbench/__init__.py")), \
        f"sent and not the repository's own: {sorted(set(sent) & set(PUT_THERE))}; the repository's own and not sent: {sorted(set(OWN) - set(sent))}"
    # the large things are often links to a disk with more room: a link is passed over like the directory it stands for
    os.makedirs(os.path.join(d, "a_disk_with_room"), exist_ok=True)
    with open(os.path.join(d, "a_disk_with_room", "file"), "w") as f:
        f.write("made-up\n")
    for name in ("runs", "replays", "data", "datasets/casp16/references", "dfbench/scoring/bin"):
        os.makedirs(os.path.dirname(os.path.join(linked, name)), exist_ok=True)
        os.symlink(os.path.join(d, "a_disk_with_room"), os.path.join(linked, name))
    assert sorted(x[2:] for x in listed(os.path.join(linked, "docker", "build.sh")) if x and not x.endswith("/")) == ["dfbench/__init__.py", "docker/build.sh"]
    # .dockerignore names the same things, and nothing of the repository's own. It named docker/context too, so the files that
    # take the place of downloads reached the builder from the script alone, and the Dockerfile's words about them held for it alone
    lines = [x.strip() for x in read(".dockerignore").split("\n") if x.strip() and not x.startswith("#")]
    assert not [x for x in lines if x.startswith("!")]
    assert [p for p in PUT_THERE if not ignored(p, lines)] == [], "what a person or a machine puts into a checkout, and a plain `docker build` would send"
    assert [p for p in OWN + ("docker/build.sh", "dfbench/__init__.py", "docker/Dockerfile") if ignored(p, lines)] == [], "the repository's own, and .dockerignore names it"
    assert not ignored(IN_PLACE_OF_A_DOWNLOAD, lines) and "docker/context/ stays in" in read("docker", "build.sh"), "a file that takes the place of a download is sent either way"
    for name in ("runs", "replays", "data", "datasets/casp16/references", "dfbench/scoring/bin"):
        assert ignored(name, lines), f"{name} as a link"
    # the check of a built session image counts as this checkout's every file the builder is sent: `jobs` among them now
    assert probe("contents").NOT_THE_REPOSITORY == (".git", "runs", "replays")
    # ... and the stage of the Dockerfile that removes them once more names each thing of the top of a checkout
    stage = " ".join(rest for word, rest in stages()["repository"][1] if word == "RUN")
    removed = re.search(r"rm -rf ([^&]*)&&", stage).group(1).split()
    assert {".git", "runs", "replays", "machine.json", "nodes.toml", "data", "docker/context", ".pytest_cache", "dfbench/scoring/bin"} == set(removed), removed
    assert "jobs" not in removed and "find . -name __pycache__ -prune -exec rm -rf {} +" in stage and "find . -name '*.pyc' -delete" in stage


def test_the_viewer_is_a_file_to_read_in_the_images_as_in_the_published_runs():
    """The sessions of the published runs met the viewer as a file without an execute bit (`python3 view/view.py`), which is
    what the repository holds. The Dockerfile made it a program in both images."""
    viewer = os.path.join(REPO, "dfbench", "viewer", "view.py")
    assert not os.stat(viewer).st_mode & 0o111, "dfbench/viewer/view.py has an execute bit in this checkout: the images take the mode it has here"
    assert "--mode='a+rX,go-w'" in read("docker", "build.sh"), "the build context keeps an execute bit where the checkout has one, and sets none"
    st = stages()
    for name, place in (("tools", "/out/tools/view/view.py"), ("repository", "dfbench/viewer/view.py")):
        words = " ".join(rest for word, rest in st[name][1] if word == "RUN")
        made = [x for part in re.findall(r"chmod 755 ([^&]*)", words) for x in part.split()]
        assert made and place not in made and not [x for x in made if "view" in x], f"the stage `{name}` of docker/Dockerfile makes the viewer a program: chmod 755 {made}"
        assert "chmod -R a+rX,go-w" in words and any("session_tools/*" in x for x in made), f"{name}: time_left is a program, and nothing is made one that the checkout does not hold as one"
    if shutil.which("git") and os.path.isdir(os.path.join(REPO, ".git")):
        r = subprocess.run(["git", "-C", REPO, "ls-files", "-s", "dfbench/viewer/view.py"], capture_output=True, text=True, timeout=60)
        assert r.returncode != 0 or not r.stdout.strip() or r.stdout.startswith("100644 "), f"git holds the viewer as a program: {r.stdout}"
    # the two probes of docker/check_image.sh ask a built image for it
    session, tools = probe("probe"), read("docker", "probe", "tools", "probe.py")
    d = T.scratch("viewer_mode")
    for mode, program in ((0o644, False), (0o755, True), (0o654, True)):
        with open(os.path.join(d, "file.py"), "w") as f:
            f.write("made-up\n")
        os.chmod(os.path.join(d, "file.py"), mode)
        assert session.runnable(os.path.join(d, "file.py")) is program, oct(mode)
    assert "st_mode & 0o111" in tools and "published runs" in tools, "the probe of the benchmark's image asks for the viewer's mode too"


def test_the_session_image_takes_its_tools_from_the_repository_and_nothing_else_of_it():
    from dfbench import config as C
    from dfbench import container as K
    st = stages()
    assert list(st) == ["fetch", "agents", "installers", "extra", "client", "tools", "system", "system-extra", "session", "tmscore", "repository", "benchmark"], list(st)
    made_of = ("fetch", "agents", "installers", "extra", "tools", "system", "system-extra", "session")       # the stages a session image can take a file from
    # the tools: the very files the code uses for a session without a container, each to its fixed place in a session's container; and the
    # agent descriptions, whole. The stage takes nothing else of what the builder is sent.
    tools = copies(st["tools"])
    assert all(source is None and dst.startswith(("/out/tools/", "/out/descriptions/")) for source, _, dst in tools), tools
    copied = {src: (os.path.basename(src) if dst == "/out/tools/" else dst[len("/out/tools/"):]) for _, sources, dst in tools for src in sources if dst.startswith("/out/tools/")}
    assert copied == {"dfbench/sandbox/llsandbox.py": "llsandbox.py", "dfbench/sandbox/init.py": "init.py", "dfbench/sandbox/relay.py": "relay.py",
                      "dfbench/session_tools/": "session_tools/", "dfbench/viewer/": "view/"}, copied
    for src in copied:
        assert os.path.exists(os.path.join(REPO, src)) and src.endswith("/") == os.path.isdir(os.path.join(REPO, src)), f"{src} is not in the repository"
    assert [(sources, dst) for _, sources, dst in tools if not dst.startswith("/out/tools/")] == [(["agents/"], "/out/descriptions/")], tools
    assert os.path.join(REPO, "agents") == C.AGENTS, "the descriptions the image holds are the directory the code reads its descriptions from"
    assert os.path.join(REPO, "dfbench/viewer") == C.VIEW and os.path.join(REPO, "dfbench/session_tools") == C.SESSION_TOOLS      # what a session gets without a container
    assert "llsandbox.py" in read("dfbench", "session.py") and os.path.join(REPO, "dfbench", "sandbox") == os.path.join(C.PACKAGE, "sandbox")
    # one layer of the session image holds both, at the places the code names
    assert copies(st["session"]) == [("tools", ["/out/"], "/opt/dfb/")], copies(st["session"])
    assert K.TOOLS == "/opt/dfb/tools" and K.DESCRIPTIONS == "/opt/dfb/descriptions" == probe("contents").DESCRIPTIONS[1].rstrip("/")
    assert K.INIT == K.TOOLS + "/init.py" and K.PYTHON == "/opt/dfb/session-python/bin/python"       # the first process of a session's container, by the image's own Python
    assert "python3 -m venv /opt/dfb/session-python" in " ".join(rest for word, rest in st["system"][1] if word == "RUN")
    assert copied == probe("contents").TOOLS, "docker/check_image.sh looks for other tools in a built image than the Dockerfile copies (docker/probe/session/contents.py)"
    assert probe("contents").DESCRIPTIONS[0] == "agents/"

    # the system of both images: built on the bare system; of the files the builder is sent it takes the list of its Python's packages and nothing
    # else; from other stages the search tools and the agent programs of the published results, in this order and with nothing after them. These
    # are the layers of the images of the published results: nothing that an option of the build changes stands in this stage.
    assert st["system"][0] == "${BASE}"
    assert copies(st["system"]) == [(None, ["docker/requirements-session.txt"], "/opt/dfb/requirements-session.txt"), ("fetch", ["/out/search"], "/opt/dfb/search"),
                                    ("agents", ["/opt/dfb/agents"], "/opt/dfb/agents")], copies(st["system"])
    assert st["system"][1][-1] == ("COPY", "--from=agents /opt/dfb/agents /opt/dfb/agents") and not any("DFB_AGENTS" in rest for _, rest in st["system"][1] + st["agents"][1] + st["fetch"][1])
    # further agent programs lie in one layer above them, and only in an image that was asked for with some: the session image is built on the
    # system as it is, or on the system with that layer
    assert st["system-extra"] == ("system", [("COPY", "--from=extra /opt/dfb/agents/extra /opt/dfb/agents/extra")]), st["system-extra"]
    assert st["session"][0] == "system${DFB_AGENTS:+-extra}", st["session"][0]
    # ... and the stages these take from: each built on the bare system or on another of them; of the builder's files they take the tools and
    # the descriptions (above), the descriptions' install steps, and what stands in for downloads, which goes to a directory no image is made of
    assert st["fetch"][0] == "${BASE}" and st["agents"][0] == "fetch" and st["tools"][0] == "${BASE}" and st["installers"][0] == "${BASE}" and st["extra"][0] == "agents"
    assert copies(st["fetch"]) == [(None, ["docker/requirements-session.txt", "docker/contex[t]"], "/dl/")] and copies(st["agents"]) == []
    assert copies(st["installers"]) == [(None, ["agents/"], "/agents/")] and copies(st["extra"]) == [("installers", ["/install"], "/install")]
    assert not any(word == "ADD" for name in made_of for word, _ in st[name][1])
    taken = {source for name in made_of for source, _, _ in copies(st[name]) if source}
    assert taken == {"fetch", "agents", "installers", "extra", "tools"}, f"a session image takes files from the stages {sorted(taken)}: never from the repository, the scorer or the docker client"
    # no entry point, no command, no directory, no account and no environment of its own: the examiner gives a session's container each (dfbench/container.py)
    for name in ("system", "system-extra", "session"):
        words = [(word, rest) for word, rest in st[name][1] if word in ("ENTRYPOINT", "CMD", "WORKDIR", "USER", "ENV", "VOLUME", "EXPOSE")]
        assert words == ([("ENTRYPOINT", "[]"), ("CMD", "[]")] if name == "session" else []), (name, words)
    # the image says which agents' programs it was built to hold: the three of the published results, then the ones the build was asked for
    label = [rest for word, rest in st["session"][1] if word == "LABEL"]
    assert len(label) == 1 and 'dfb.agents="' + ",".join(PUBLISHED_AGENTS) + '${DFB_AGENTS:+,}${DFB_AGENTS}"' in label[0], label

    # the benchmark's image is that image, a docker client and the repository
    assert st["benchmark"][0] == "session" and copies(st["benchmark"]) == [("client", ["/out/docker"], "/usr/local/bin/docker"), ("repository", ["/repo"], "/opt/dream-folding-bench")]
    assert ("ENTRYPOINT", '["/opt/dream-folding-bench/dfb"]') in st["benchmark"][1]
    env = " ".join(rest for word, rest in st["benchmark"][1] if word == "ENV")
    assert "/usr/local/bin" in re.search(r"PATH=(\S+)", env).group(1).split(":"), "the docker client is on the search path of the benchmark's container"
    assert st["client"][0] == "fetch" and copies(st["client"]) == [] and "download.docker.com/linux/static/stable/x86_64/docker-${DOCKER_CLIENT_VERSION}.tgz" in " ".join(r for _, r in st["client"][1])
    assert 'echo "$DOCKER_CLIENT_SHA256  docker.tgz" | sha256sum -c -' in " ".join(r for _, r in st["client"][1]), "the client's archive is held to its checksum"
    # docker/build.sh names both by one tag, which is the version unless another is asked for, as the code looks for them
    text = read("docker", "build.sh")
    assert 'tag="${tag:-$version}"' in text and 'image="${DFB_IMAGE:-dream-folding-bench:$tag}"' in text and 'session="${DFB_SESSION_IMAGE:-dream-folding-bench-session:$tag}"' in text
    assert "--target session" in text and 'simage="${DFB_SESSION_IMAGE:-dream-folding-bench-session:${tag:-$version}}"' in read("docker", "check_image.sh")
    if not os.environ.get("DFB_SESSION_IMAGE") and not C.MACHINE.get("DFB_SESSION_IMAGE"):
        from dfbench import __version__
        assert C.SESSION_IMAGE == f"dream-folding-bench-session:{__version__}"


def test_an_agent_program_gets_into_the_images_by_the_install_step_beside_its_description():
    """docker/build.sh --agents NAME: agents/<name>/install.sh runs in the build, installs below /opt/dfb/agents/extra/<name>/
    and names its program there; the image's record names the same place, which is where the examiner starts it."""
    steps, record = install_steps(), json.loads(read("docker", "machine.docker.json"))
    assert {"opencode", "antigravity"} <= set(steps), sorted(steps)
    for name, text in steps.items():
        home = f"/opt/dfb/agents/extra/{name}/"
        a = json.loads(read("agents", name, "agent.json"))
        assert subprocess.run(["sh", "-n", os.path.join(REPO, "agents", name, "install.sh")], capture_output=True, timeout=30).returncode == 0, name
        programs = re.findall(r"^PROGRAM=([^\s#]*)", text, re.M)
        assert len(programs) == 1 and programs[0].startswith(home) and ".." not in programs[0], f"agents/{name}/install.sh names its program once, below {home}: {programs}"
        assert record.get(harness(name)) == programs[0], f"the image's record names {record.get(harness(name))} for {name}; its install step puts the program at {programs[0]}"
        assert re.findall(r"^VERSION=([^\s#]+)", text, re.M) == [a["version"]], f"agents/{name}/install.sh installs the version its description was written for ({a['version']})"
        assert a["version"] in a.get("about", ""), name
        # pinned: what is downloaded is held to a checksum that is written in the step, before anything of it is used
        code = "\n".join(x for x in text.split("\n") if not x.lstrip().startswith("#"))
        sums = re.findall(r"^[A-Z0-9_]*SHA(?:256|512)=([0-9a-f]+)$", code, re.M)
        assert sums and all(len(s) in (64, 128) for s in sums) and len(re.findall(r"sha(?:256|512)sum -c -", code)) >= code.count("curl "), \
            f"agents/{name}/install.sh: every download is checked against a checksum of its own ({len(sums)} checksums for {code.count('curl ')} downloads)"
        assert code.startswith("set -eu") or "\nset -eu\n" in code, f"agents/{name}/install.sh stops at the first step that fails"
        # it writes into its own directory: no other place of the image is named in it
        other = [x for x in re.findall(r"/opt/dfb[A-Za-z0-9_./-]*", code) if not (x + "/").startswith(home)]
        assert not other and not re.search(r"(^|[\s\"'=])/(usr|etc|bin|lib|var|root|home)/", code), f"agents/{name}/install.sh names places outside {home}: {other}"
        assert os.access(os.path.join(REPO, "agents", name, "install.sh"), os.X_OK), name
    # the record names a program for the three of the published results (in every image) and for the agents that bring an install step, and for no other
    named = {k: v for k, v in record.items() if k.startswith("HARNESS_")}
    assert set(named) == {harness(n) for n in PUBLISHED_AGENTS} | {harness(n) for n in steps}, sorted(named)
    assert all(not named[harness(n)].startswith("/opt/dfb/agents/extra/") and named[harness(n)].startswith("/opt/dfb/agents/") for n in PUBLISHED_AGENTS), named
    # the stage that runs the steps keeps the directory of the further programs alone, and holds each step to its own
    extra = " ".join(rest for word, rest in stages()["extra"][1] if word == "RUN")
    assert 'sh "$step"' in extra and "PROGRAM=" in extra and '"$home"/?*)' in extra and "exit 1" in extra, "the stage runs each step, and stops when one fails or names no program of its own"


def test_the_build_is_told_the_tag_and_the_further_agents():
    """docker/build.sh with a stand-in for the docker command, which writes down what it is called with and builds nothing:
    --tag names both images, --agents reaches the builder as the Dockerfile's argument, and what cannot be built is
    refused before the builder is called."""
    d = T.scratch("build_options")
    stand_in, calls = os.path.join(d, "docker"), os.path.join(d, "calls.jsonl")
    with open(stand_in, "w") as f:
        f.write("#!/usr/bin/env python3\nimport json, sys\nopen(%r, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\nsys.exit(1)\n" % calls)
    os.chmod(stand_in, 0o755)

    def build(*options):
        """-> (exit code, what it said, the calls of the docker command)"""
        for _ in range(3):                                               # (again where a file of the checkout was written while the script read it: it stops then)
            if os.path.exists(calls):
                os.remove(calls)
            r = subprocess.run([os.path.join(HERE, "build.sh"), *options], capture_output=True, text=True, timeout=300, cwd="/",
                               env={k: v for k, v in dict(os.environ, DFB_DOCKER=stand_in, TMPDIR=d).items() if k not in ("DFB_IMAGE", "DFB_SESSION_IMAGE")})
            if "could not be gathered for the builder" not in r.stderr:
                break
        return r.returncode, r.stdout + r.stderr, T.read_jsonl(calls) if os.path.exists(calls) else []

    from dfbench import __version__
    code, said, called = build()
    assert code != 0 and len(called) == 1 and called[0][0] == "build", (said[-500:], called)        # (the stand-in builds nothing: the script stops at its first call)
    words = called[0]
    assert words[words.index("-t") + 1] == f"dream-folding-bench:{__version__}" and "DFB_AGENTS" not in " ".join(words), f"the default: the version's tag, and no further agent: {words}"
    code, said, called = build("--tag", "1.0.0-try", "--agents", "opencode,antigravity", "--no-cache")
    words = called[0]
    assert words[words.index("-t") + 1] == "dream-folding-bench:1.0.0-try" and "--no-cache" in words, words
    assert "DFB_AGENTS=opencode,antigravity" in words and words[words.index("DFB_AGENTS=opencode,antigravity") - 1] == "--build-arg", words
    assert f"DFB_VERSION={__version__}" in words, "another tag is another name, not another version: the image's label is the version of the code, which the examiner asks for"
    for options, why in ((("--agents", "claude-code"), "in every image"), (("--agents", "baseline-extended"), "no install step"), (("--agents", "no-such-agent"), "no description"),
                         (("--agents", "opencode,opencode"), "named twice"), (("--agents", "../x"), "not the name of a description"), (("--tag", "a/b:c"), "the tag alone"),
                         (("--agents", "opencode", "--record"), "--record without --agents"), (("--agents",), "needs a value"), (("--tag",), "needs a value"),
                         (("--target", "session"), "builds both images itself"), (("--target=session",), "it takes no --target")):
        code, said, called = build(*options)
        assert code == 2 and why in said and not called, f"docker/build.sh {' '.join(options)}: exit code {code}, {len(called)} calls of docker, and it said: {said[-400:]}"


def test_the_probe_of_the_session_image_builds_a_sessions_sandbox():
    """docker/probe/session/probe.py runs inside the session image, which has no session.py to ask: it writes the sandbox of a
    session itself. Its rules are held against the ones session.py writes."""
    p = probe("probe")
    flat = re.sub(r"\s+", "", read("dfbench", "session.py"))
    assert ",".join(json.dumps(x) for x in p.SYSTEM) in flat, "the first rules of a session's sandbox (dfbench/session.py) are not the probe's SYSTEM any more"
    from dfbench import container as K
    assert (p.TOOLS, p.WORK, p.PRIVATE, p.EVALUATE) == (K.TOOLS, K.WORK, K.PRIVATE, K.EVALUATE) and p.PYTHON + "/bin/python" == K.PYTHON
    box = p.box("/opt/dfb/agents/claude", search=True, rx=["/tools/evaluate"], ro=["/opt/dfb/tools/view"])
    assert box[:2] == ["/usr/bin/python3", "/opt/dfb/tools/llsandbox.py"] and box[-1] == "--" and box[2:2 + len(p.SYSTEM)] == p.SYSTEM
    rules = list(zip(box[2::2], box[3::2]))
    assert ("--rwx", "/work") in rules and ("--rw", "/session") in rules and ("--rx", "/opt/dfb/session-python") in rules and ("--rxf", "/opt/dfb/agents/claude") in rules
    writable = [v for k, v in rules if k in ("--rw", "--rwx", "--rwf")]
    assert writable == ["/dev/null", "/work", "/session"], f"the probe's sandbox lets a session write {writable}"
    assert not any(k in ("--allow-unix-sockets", "--allow-netlink", "--tcp-connect", "--pty", "--proc", "--listen") for k in box), "the probe's sandbox is wider than a session's"
    assert set(p.TOOL_FILES) == {"llsandbox.py", "init.py", "relay.py", "session_tools/time_left", "view/view.py"}
    # What the probe says of the first process of a session's container is what dfbench/container.py writes and what that
    # process takes (dfbench/sandbox/init.py). The words showed an earlier line: the image's Python given init.py without -I.
    line = f"--entrypoint {K.PYTHON} IMAGE -I {K.INIT} -- "
    assert line in p.__doc__, f"docker/probe/session/probe.py shows another first line of a session's container than `{line}`"
    if not os.path.exists("/.dockerenv") and not os.environ.get("DFB_EXAMINER_CONTAINER"):      # (in a container the examiner's code asks Docker for its own mounts first)
        d = T.scratch("probe_first_process")
        for sub in ("work", "private"):
            os.makedirs(os.path.join(d, sub))
        cmd = K.command([K.PYTHON, "-", "{}"], cpus=[0], name="dfb-test-first-process", image="an-image:1", mounts=dict(workspace=d + "/work", private=d + "/private"))
        at = cmd.index("an-image:1")
        assert f"--entrypoint {cmd[cmd.index('--entrypoint') + 1]} IMAGE {' '.join(cmd[at + 1:at + 4])} " == line and cmd[at + 4:] == [K.PYTHON, "-", "{}"], cmd[at:]
    usage = re.search(r"^    init\.py ((?:\[--[a-z-]+(?: [A-Z]+)?\] )+)-- CMD", read("dfbench", "sandbox", "init.py"), re.M)
    options = re.findall(r"--[a-z-]+", usage.group(1)) if usage else []
    assert len(options) >= 5 and "--env" in options, f"the first lines of dfbench/sandbox/init.py name its options: {options}"
    told = p.__doc__.split("has options besides", 1)[1].split("\n\n", 1)[0]
    assert sorted(re.findall(r"--[a-z-]+", told)) == sorted(o for o in options if o != "--socket"), \
        f"docker/probe/session/probe.py says the first process of a session's container takes {sorted(re.findall(r'--[a-z-]+', told))}; init.py takes {options}"


def test_the_check_of_a_session_image_finds_what_must_not_be_in_it():
    """docker/check_image.sh lists the files of a built session image and gives the list to docker/probe/session/contents.py.
    Here that program is given made-up lists: one of an image as it should be, and the same with one thing of the examiner."""
    import contextlib
    import hashlib
    import io
    c = probe("contents")
    d = T.scratch("session_image_contents")
    whole = c.checkout()                                                              # (the checksums of the checkout, taken once for all the lists below)
    c.checkout = lambda: whole

    def sha(*path):
        with open(os.path.join(REPO, *path), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

    def judged(more_names=(), more_files=(), without=()):
        """-> what the program says of a list: {"tools": (passed, its words), "descriptions": (passed, its words), "examiner": (passed, its words)}"""
        files = {f"/usr/lib/made-up/{k}": hashlib.sha256(str(k).encode()).hexdigest() for k in range(1200)}
        files.update({place: sha(src) for place, src in c.tool_files().items()})
        files.update({place: sha(src) for place, src in c.description_files().items()})
        files["/opt/dfb/requirements-session.txt"] = sha("docker", "requirements-session.txt")
        files.update(dict(more_files))
        for place in without:
            del files[place]
        names = ["/", "/usr", "/usr/lib", "/opt/dfb/tools", "/opt/dfb/descriptions"] + sorted(files) + list(more_names)
        with open(os.path.join(d, "list.txt"), "w") as f:
            f.write("\n".join(names) + "\n==== checksums\n" + "".join(f"{h}  {n}\n" for n, h in sorted(files.items())))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = c.main([os.path.join(d, "list.txt")])
        said = {m.group(2): (m.group(1) == "ok", m.group(3)) for m in re.finditer(r"^PROBE (ok|FAIL) +(tools|descriptions|examiner): (.*)$", out.getvalue(), re.M)}
        assert set(said) == {"tools", "descriptions", "examiner"} and (code == 0) == all(v[0] for v in said.values()), out.getvalue()
        return said

    good = judged()
    assert good["tools"][0] and good["descriptions"][0] and good["examiner"][0], good
    assert set(c.tool_files()) == {"/opt/dfb/tools/" + n for n in probe("probe").TOOL_FILES}, "the two programs of the check do not look for the same tools"
    # the agent descriptions: every file of agents/ at its place under /opt/dfb/descriptions, to the byte, and nothing else there; no cache of Python
    told = c.description_files()
    assert {"/opt/dfb/descriptions/README.md", "/opt/dfb/descriptions/claude-code/agent.json", "/opt/dfb/descriptions/baseline-extended/extended.py",
            "/opt/dfb/descriptions/opencode/install.sh"} <= set(told) and not [p for p in told if "__pycache__" in p or p.endswith(".pyc")], sorted(told)[:5]
    assert all(src == "agents/" + place[len("/opt/dfb/descriptions/"):] for place, src in told.items())
    assert not judged(more_files={"/opt/dfb/descriptions/claude-code/agent.json": "0" * 64})["descriptions"][0], "a description that is not this checkout's"
    assert not judged(without=["/opt/dfb/descriptions/gemini-cli/agent.json"])["descriptions"][0], "a description that is missing"
    said = judged(more_files={"/opt/dfb/descriptions/more/agent.json": "1" * 64})
    assert not said["descriptions"][0] and not said["examiner"][0] and said["tools"][0], f"a description the checkout does not have: {said}"
    said = judged(more_files={"/opt/dfb/descriptions/claude-code/__pycache__/x.cpython-312.pyc": "2" * 64})
    assert not said["descriptions"][0], "what Python caches beside a description is no part of the image"
    # a tool that is not this checkout's file, one that is missing, a file among the tools that the repository does not have
    assert not judged(more_files={"/opt/dfb/tools/llsandbox.py": "0" * 64})["tools"][0]
    assert not judged(without=["/opt/dfb/tools/init.py"])["tools"][0]
    assert not judged(more_files={"/opt/dfb/tools/more.py": "1" * 64})["tools"][0]
    # by content, under any name: the benchmark's code, the target set, an agent description, the scorer's source, the image's own machine file
    for path in (("dfbench", "run.py"), ("datasets", "casp16", "set.json"), ("agents", "claude-code", "agent.json"), ("dfbench", "scoring", "tmscore", "TMscore.cpp"),
                 ("docker", "machine.docker.json"), ("dfbench", "sandbox", "gateway_vertex.py")):
        said = judged(more_files={"/usr/lib/made-up/innocent.txt": sha(*path)})
        assert not said["examiner"][0] and "/".join(path) in said["examiner"][1] and said["tools"][0], (path, said)
    references = os.path.join(REPO, "datasets", "casp16", "references")
    if os.path.isdir(references) and os.listdir(references):                          # (not in the repository: examiner-side files of a machine that has them)
        said = judged(more_files={"/var/tmp/a.dat": sha("datasets", "casp16", "references", sorted(os.listdir(references))[0])})
        assert not said["examiner"][0] and "references" in said["examiner"][1], said
    # a tool's text in a second place is no tool: the copy under /opt/dfb/tools is the only one
    assert not judged(more_files={"/usr/local/bin/sandbox": sha("dfbench", "sandbox", "llsandbox.py")})["examiner"][0]
    # by name, whatever the content
    unit = json.loads(read("datasets", "casp16", "set.json"))["targets"][0]["units"][0]["unit"]
    for name, what in (("/opt/x/set.json", "a dataset"), (f"/var/tmp/{unit}.pdb", "a reference structure"), ("/usr/local/bin/TMscore", "the scorer"),
                       ("/opt/x/score.py", "the scorer"), ("/opt/dream-folding-bench/dfbench/run.py", "the benchmark's code"),
                       ("/opt/a/claude-code/agent.json", "an agent description"),
                       ("/root/.config/gcloud/application_default_credentials.json", "a credentials file"), ("/home/examiner/.codex/auth.json", "a credentials file"),
                       ("/usr/bin/docker", "a docker client"), ("/run/docker.sock", "a docker client")):
        said = judged(more_names=[name])
        assert not said["examiner"][0] and what in said["examiner"][1], (name, said)
    # ... and what a session image does hold under names that look alike is passed: the packages' own tests and data, npm's settings file
    for name in ("/opt/dfb/session-python/lib/python3.12/site-packages/numpy/tests", "/opt/dfb/session-python/lib/python3.12/site-packages/scipy/datasets",
                 "/opt/dfb/agents/node/lib/node_modules/npm/.npmrc", "/opt/dfb/session-python/lib/python3.12/site-packages/pip/_internal/network/session.py",
                 "/usr/share/doc/docker-like/README", "/opt/dfb/evaluators/openmm/openmm/app/data/tip3p.pdb"):
        assert judged(more_names=[name])["examiner"][0], name
    out = io.StringIO()
    with contextlib.redirect_stdout(out):                                             # what docker/check_image.sh compares inside the benchmark's image
        assert c.main(["--pairs"]) == 0
    pairs = out.getvalue().split("\n")
    assert pairs[0] == "dfbench/sandbox/llsandbox.py tools/llsandbox.py" and "agents descriptions" in pairs and len(out.getvalue().split()) == 2 * (len(c.TOOLS) + 1)


def test_the_check_of_a_session_image_knows_reference_structures_that_lie_behind_a_link():
    """`datasets/<name>/references` is often a link to a disk with more room. The check passes over every link, and so it
    passed over the reference structures on such a machine: it knew none of them by content, and an image that held one
    under another name passed. That one link is followed, and no other. With a made-up checkout: nothing of this one
    is read, and no image."""
    import contextlib
    import hashlib
    import io
    c = probe("contents")
    d = T.scratch("session_image_linked_references")
    repo, disk, away = os.path.join(d, "checkout"), os.path.join(d, "disk"), os.path.join(d, "away")
    for path, text in ((repo + "/datasets/linked/set.json", '{"targets": []}'), (repo + "/datasets/plain/references/P1-D1.pdb", "ATOM plain\n"), (repo + "/dfbench/run.py", "code\n"),
                       (disk + "/L1-D1.pdb", "ATOM linked\n"), (disk + "/more/L2-D1.pdb", "ATOM deeper\n"), (away + "/notes.txt", "no file of the checkout\n")):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    os.symlink(disk, repo + "/datasets/linked/references")                             # the references of one dataset: a link to another disk
    os.symlink(away, repo + "/datasets/linked/other")                                  # every other link is passed over, as before: beside the references,
    os.symlink(away, repo + "/elsewhere")                                              # at the top of the checkout,
    os.symlink(away + "/notes.txt", repo + "/datasets/plain/references/notes.txt")     # and a link to a file among references
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
    was, c.REPO = c.REPO, repo
    try:
        ours, n, references = c.checkout()
        assert sorted(ours.values()) == ["datasets/linked/references/L1-D1.pdb", "datasets/linked/references/more/L2-D1.pdb", "datasets/linked/set.json",
                                         "datasets/plain/references/P1-D1.pdb", "dfbench/run.py"], f"the files of the checkout that the check knows by content: {sorted(ours.values())}"
        assert (n, references) == (5, 3) and ours[sha("ATOM linked\n")] == "datasets/linked/references/L1-D1.pdb", (n, references)
        # ... and an image that holds such a reference under another name is refused, by its content
        files = {f"/usr/lib/made-up/{k}": sha(str(k)) for k in range(1200)}
        files["/var/tmp/a.dat"] = sha("ATOM linked\n")
        with open(os.path.join(d, "list.txt"), "w") as f:
            f.write("\n".join(["/", "/usr", "/usr/lib"] + sorted(files)) + "\n==== checksums\n" + "".join(f"{h}  {p}\n" for p, h in sorted(files.items())))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = c.main([os.path.join(d, "list.txt")])
    finally:
        c.REPO = was
    said = re.search(r"^PROBE (ok|FAIL) +examiner: (.*)$", out.getvalue(), re.M)
    assert code == 1 and said and said.group(1) == "FAIL" and "/var/tmp/a.dat is datasets/linked/references/L1-D1.pdb of this checkout" in said.group(2), out.getvalue()


def test_the_check_of_the_further_agent_programs_of_an_image():
    """docker/probe/session/extra.py judges each further agent program of a session image: the record and the install step
    name one place, the program is a file there, and it starts in a session's container with the version of its
    description. Here with made-up lists of an image's files and made-up answers of the program; nothing is started."""
    e = probe("extra")
    record = json.loads(read("docker", "machine.docker.json"))
    place = record["HARNESS_OPENCODE"]
    version = json.loads(read("agents", "opencode", "agent.json"))["version"]
    asked = []

    def starts(a):
        asked.append(a["name"])
        return True, version

    ok, line = e.judge("opencode", {place: "0" * 64}, record, starts)
    assert ok and place in line and version in line and asked == ["opencode"], line
    ok, line = e.judge("opencode", {"/opt/dfb/agents/claude": "0" * 64}, record, starts)
    assert not ok and "no file" in line and "docker/build.sh --agents opencode" in line and asked == ["opencode"], f"a program that is not where the record says is not asked: {line}"
    ok, line = e.judge("opencode", {place: "0" * 64}, dict(record, HARNESS_OPENCODE="/opt/dfb/agents/extra/opencode/elsewhere"), starts)
    assert not ok and "install.sh" in line and "elsewhere" in line, line
    ok, line = e.judge("opencode", {place: "0" * 64}, dict(record, HARNESS_OPENCODE="/usr/bin/opencode"), starts)
    assert not ok and "below /opt/dfb/agents/extra/opencode/" in line, line
    ok, line = e.judge("opencode", {place: "0" * 64}, {k: v for k, v in record.items() if k != "HARNESS_OPENCODE"}, starts)
    assert not ok and "no program" in line, line
    ok, line = e.judge("opencode", {place: "0" * 64}, record, lambda a: (True, "9.9.9"))
    assert not ok and "9.9.9" in line and version in line, f"another version than the description was written for: {line}"
    ok, line = e.judge("opencode", {place: "0" * 64}, record, lambda a: (False, "`opencode --version` ended with exit code 134 in a session's container"))
    assert not ok and "does not start" in line and "134" in line, line
    ok, line = e.judge("no-such-agent", {}, record, starts)
    assert not ok and "no description" in line, line
    assert e.step_names("opencode") == place and e.step_names("claude-code") is None and e.PUBLISHED == PUBLISHED_AGENTS


def test_the_documents_say_that_build_sh_is_the_way_to_build_and_what_a_plain_build_lacks():
    """The Dockerfile's first lines said that a plain `docker build -f docker/Dockerfile .` gives the benchmark's image and
    sends everything in the directory, runs included. It sends what .dockerignore does not name; and the image it gives
    does not say which version of the code it was built from, which the examiner asks a session's image. Such a build
    was never made: the documents name the script as the way, and say what the other lacks."""
    text = read("docker", "Dockerfile")
    head = text.split("\nARG ", 1)[0]
    assert "Build with\n# docker/build.sh" in head and "is not a way to the benchmark's images, and has not been tried" in head and ".dockerignore" in head, head[-900:]
    assert "sends everything" not in head and "gives the benchmark's image" not in head and "gives the session image" not in head
    manual = " ".join(read("docker", "README.md").split())
    assert "**`docker/build.sh` is the way to build.** A plain `docker build -f docker/Dockerfile .` is not, and has not been tried." in manual
    assert "even after a plain" not in manual and "such a build gives the session image" not in manual
    # what a plain build lacks is what the code asks for: the version, which the script tells the build and an image says in its label
    args = arguments()
    assert args["DFB_VERSION"] == "unknown" and args["DFB_COMMIT"] == "unknown", "without the script the build knows neither the version nor the commit"
    label = " ".join(rest for word, rest in stages()["session"][1] if word == "LABEL")
    assert 'org.opencontainers.image.version="${DFB_VERSION}"' in label
    from dfbench import __version__
    from dfbench import container as K
    import inspect
    asked = inspect.getsource(K.image_ready)
    assert "org.opencontainers.image.version" in asked and "!= __version__" in asked and __version__ != "unknown", "the examiner holds a session's image to the version of this code"
    script = read("docker", "build.sh")
    assert script.count('--build-arg DFB_VERSION="$version" --build-arg DFB_COMMIT="$commit"') == 2, "the script tells both of its builds the version and the commit"
    assert "DFB_VERSION" in manual and "refuses one that does not say this code's" in manual
    # .dockerignore says so itself, to whoever opens it before a plain build
    ignore = read(".dockerignore")
    assert "The images are built with docker/build.sh (docker/README.md)" in ignore and "docker/context/ is not named here" in ignore


def test_the_machine_file_of_the_image_names_only_settings_the_code_reads():
    known = settings_read() | {harness(n) for n in install_steps()}      # (the program of every agent that brings an install step: the code reads HARNESS_<NAME> of any agent)
    m = json.loads(read("docker", "machine.docker.json"))
    stray = [k for k in m if not k.startswith("_") and k not in known]
    assert not stray, stray
    for k, v in m.items():
        if not k.startswith("_"):
            assert v.startswith(("/opt/dfb", "/data", "/runs")), (k, v)               # the image's own places and where `dfb --docker` mounts
    from dfbench import docker
    assert docker.REPO == "/opt/dream-folding-bench" and f"WORKDIR {docker.REPO}" in read("docker", "Dockerfile")
    assert m["RUNTIME"] == m["DFB_HOME"] + "/session-python" and m["PDB_VIEWS"] == "/data/pdb_views" and m["RUNS"] == "/runs"
    for ds in ("casp16", "casp12"):
        for db in json.loads(read("datasets", ds, "dataset.json"))["seqdb"]:
            assert m[db["key"]] == "/data/seqdb/" + db["name"], db                     # where dfbench/docker.py mounts each database


def test_the_example_machine_file_names_every_setting_and_changes_nothing():
    ex = json.loads(read("machine.example.json"))
    keys = {k for k in ex if not k.startswith("_")}
    assert keys == settings_read(), (sorted(settings_read() - keys), sorted(keys - settings_read()))
    assert all("_" + k in ex and len(ex["_" + k]) > 20 for k in keys)                # one line about each
    d = T.scratch("machine_example")
    with open(os.path.join(d, "empty.json"), "w") as f:
        f.write("{}")
    code = ("import json; from dfbench import config as C; from dfbench import datasets, agents; "
            "print(json.dumps(dict(data=C.DATA, home=C.HOME, runtime=C.RUNTIME, search=C.SEARCH_TOOLS, views=C.PDB_VIEWS, cores=len(C.SESSION_CORES), gap=C.START_GAP, limit=C.FILE_LIMIT, "
            "turns=C.TURNS, runs=C.RUNS, replays=C.REPLAYS, ev={k: v['rx'] for k, v in C.EVALUATORS.items()}, db={n: datasets.seqdb(n) for n in datasets.names()}, "
            "prog={n: agents.load(n)['program'] for n in agents.names()}), sort_keys=True))")
    env = {k: v for k, v in os.environ.items() if k not in keys and not k.startswith(("DFB_", "HARNESS_", "SEQDB_"))}
    code = code.replace("for n in agents.names()", "for n in %r" % (PUBLISHED_AGENTS,))        # (other agents' descriptions may be half-written; these three are the image's)
    out = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=d, env=dict(env, PYTHONPATH=REPO, DFB_MACHINE=m))
           for m in (os.path.join(d, "empty.json"), os.path.join(REPO, "machine.example.json"))]
    assert out[0].returncode == 0 and out[0].stdout and out[0].stdout == out[1].stdout, (out[0].stderr[-300:], out[1].stderr[-300:])


def test_the_price_list_has_the_form_the_code_reads():
    from dfbench import config as C
    p = C.prices()
    assert p["prices"] and set(p["prices"]) == set(p["read"]) and set(p["long"]) <= set(p["prices"])
    # Every model of a published run whose cost is worked out from this list has a price in it. (The list was held to a
    # number of entries instead, eight: a model of which no run is published was then taken out of it, rightly.)
    published, needed = os.path.join(REPO, "results", "published"), set()
    for name in sorted(os.listdir(published)) if os.path.isdir(published) else []:
        try:
            with open(os.path.join(published, name, "run.json")) as f:
                head = json.load(f)
        except (OSError, ValueError):
            continue
        if head.get("harness") == "gemini-cli":                            # (Gemini CLI reports token counts and no cost: dfbench/session.py prices them)
            needed.add(head.get("model"))
    assert needed <= set(p["prices"]), f"published runs of Gemini CLI whose model has no price: {sorted(needed - set(p['prices']))}"
    for model, v in p["prices"].items():
        assert len(v) == 3 and all(isinstance(x, (int, float)) and x > 0 for x in v) and v[2] < v[0] < v[1], (model, v)       # cached input < input < output
    for model, (tokens, v) in p["long"].items():
        assert tokens > 100000 and len(v) == 3 and all(a >= b for a, b in zip(v, p["prices"][model])), model                  # a longer request never costs less
    assert all(re.search(r"\d{4}", day) for day in p["read"].values())


def test_the_probes_of_the_image_are_whole_agent_descriptions():
    from dfbench import agents
    for name in ("tools", "version-claude", "version-gemini", "version-codex"):
        a = agents.load(os.path.join(HERE, "probe", name))
        assert not agents.check(a), (name, agents.check(a))
        assert list(a["endpoints"]) == ["none"], name                                  # no model, no network
    assert os.access(os.path.join(HERE, "probe", "tools", "probe.py"), os.X_OK)
    for a in ("version-claude", "version-gemini", "version-codex"):                       # the session image's probe takes these three as they are
        d = json.loads(read("docker", "probe", a, "agent.json"))
        assert d["argv"] == ["{PROGRAM}", "--version"] and os.path.sep not in d["program"], a
        assert not set(re.findall(r"\{([A-Z_]+)\}", json.dumps(d.get("env", {})))) - {"PRIVATE", "WORKDIR", "PROGRAM"}, a      # what docker/probe/session/probe.py fills in
    for script in ("build.sh", "check_image.sh", "versions.sh"):
        assert os.access(os.path.join(HERE, script), os.X_OK), script
        assert subprocess.run(["bash", "-n", os.path.join(HERE, script)], capture_output=True, timeout=30).returncode == 0, script
    # the image's check and the image's own list of its contents find a further agent program by the line its install step names it in, as the build does
    line = "sed -n 's/^PROGRAM=\\([^ #]*\\).*$/\\1/p'"
    assert line in read("docker", "versions.sh") and line in read("docker", "Dockerfile"), "the build and the image's list of its contents read the line PROGRAM=... of an install step alike"


if __name__ == "__main__":
    T.main(globals())
