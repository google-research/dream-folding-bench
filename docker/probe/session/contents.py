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
"""Does a session image hold anything of the examiner? Reads a list of its files; runs on this machine, beside the checkout.

    docker run --rm --network none --read-only IMAGE /bin/sh -c \
        'find / -xdev -print; echo "==== checksums"; find / -xdev -type f -exec sha256sum {} +' > LIST
    python3 docker/probe/session/contents.py LIST        three lines that begin with `PROBE` (docker/check_image.sh reads them)
    python3 docker/probe/session/contents.py --pairs     what the image takes from the repository, and where it puts it below /opt/dfb

  tools          the files under /opt/dfb/tools are, to the byte, the files of this checkout that docker/Dockerfile copies
                 there, and there is no other file
  descriptions   the files under /opt/dfb/descriptions are, to the byte, the files of this checkout's directory agents/
                 (without what Python caches there), and there is no other file
  examiner       by content: no other file of this checkout is in the image, whatever its name there (the repository, the
                 datasets, the scorer, the tests, this machine's settings, and the reference structures when they are
                 here); by name: no dataset (set.json), no reference structure, no scorer, nothing of the benchmark's
                 code, no agent description outside /opt/dfb/descriptions, no credentials file, no docker client
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
# What the session image takes from the repository: {file or directory of the repository: where under /opt/dfb/tools}.
# docker/test_docker_files.py holds this equal to the COPY lines of docker/Dockerfile.
TOOLS = {"dfbench/sandbox/llsandbox.py": "llsandbox.py", "dfbench/sandbox/init.py": "init.py", "dfbench/sandbox/relay.py": "relay.py",
         "dfbench/session_tools/": "session_tools/", "dfbench/viewer/": "view/"}
# ... and the agent descriptions, whole: the directory of the repository, and where it is in the image. A description's own
# files reach a session's container from there when the examiner cannot mount its checkout (it runs in a container itself).
DESCRIPTIONS = ("agents/", "/opt/dfb/descriptions/")
ALSO = {"docker/requirements-session.txt": "/opt/dfb/requirements-session.txt"}      # the list its Python was installed from
NOT_THE_REPOSITORY = (".git", "runs", "replays")                         # at the top of a checkout: what it holds besides (runs can be hundreds of gigabytes)
CACHES = ("__pycache__", ".pytest_cache")                                # anywhere in it
EXAMINER = [("a dataset", r"(^|/)(set\.json|dataset\.json|resources_[a-z-]+\.md)$"),
            ("the scorer", r"(^|/)(TMscore(\.cpp)?|score\.py|pdbio\.py)$"),
            ("the benchmark's code", r"(^|/)(dfbench|dream-folding-bench|machine\.json)(/|$)"),
            ("an agent description", r"(^|/)agent\.json$"),
            ("a credentials file", r"(^|/)(application_default_credentials\.json|auth\.json|credentials(\.json|\.db)?|\.credentials\.json|\.netrc|\.git-credentials"
                                   r"|id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|access_tokens\.db|\.ssh|\.aws|\.codex|\.claude|\.gemini|\.docker|gcloud|creds)$"),
            ("a docker client", r"(^|/)(docker|dockerd|docker\.sock|docker-compose|docker-proxy|docker-init|containerd|containerd-shim[^/]*|ctr|runc|podman|nerdctl|kubectl"
                                r"|buildah|crictl)$")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tool_files():
    """{path in the image: file of this checkout} of everything the image takes from the repository into /opt/dfb/tools."""
    out = {}
    for src, dst in TOOLS.items():
        if src.endswith("/"):
            for dp, dn, fs in os.walk(os.path.join(REPO, src)):
                dn[:] = [d for d in dn if d != "__pycache__"]
                for f in fs:
                    if not f.endswith(".pyc"):
                        rel = os.path.relpath(os.path.join(dp, f), os.path.join(REPO, src))
                        out["/opt/dfb/tools/" + dst + rel] = os.path.join(src, rel)
        else:
            out["/opt/dfb/tools/" + dst] = src
    return out


def description_files():
    """{path in the image: file of this checkout} of the agent descriptions: every file of agents/ but what Python caches."""
    src, dst = DESCRIPTIONS
    out = {}
    for dp, dn, fs in os.walk(os.path.join(REPO, src)):
        dn[:] = [d for d in dn if d not in CACHES]
        for f in fs:
            if not f.endswith(".pyc"):
                rel = os.path.relpath(os.path.join(dp, f), os.path.join(REPO, src))
                out[dst + rel] = os.path.join(src, rel)
    return out


def held(want, files, under, what):
    """Is what the image holds under a directory exactly the files of this checkout that belong there (`want`: {path in
    the image: file of this checkout})? -> what is not: a file that is missing, that differs, or that the checkout has not."""
    bad = [f"{p} is missing" for p in sorted(want) if p not in files and os.path.isfile(os.path.join(REPO, want[p]))]
    bad += [f"{want[p]} is not in this checkout" for p in sorted(want) if not os.path.isfile(os.path.join(REPO, want[p]))]
    bad += [f"{p} is not {want[p]} of this checkout" for p in sorted(want)
            if p in files and os.path.isfile(os.path.join(REPO, want[p])) and files[p] != sha256(os.path.join(REPO, want[p]))]
    return bad + [f"{p} is no {what}" for p in sorted(files) if p.startswith(under) and p not in want]


def checkout():
    """Every file of this checkout that is not empty, the reference structures and this machine's settings among them.
    No link is followed but one: `datasets/<name>/references` is often a link to a disk with more room, and what lies
    behind it are the reference structures. (Passed over like every link, they were not among the checksums on such a
    machine, and an image that held one under another name passed the check.)
    -> ({checksum: file}, how many files, how many of them reference structures)"""
    out, n, references = {}, 0, 0
    base = os.path.join(REPO, "datasets")
    linked = [os.path.join(base, ds, "references") for ds in sorted(os.listdir(base))] if os.path.isdir(base) else []
    for top in [REPO] + [p for p in linked if os.path.islink(p) and os.path.isdir(p)]:
        for dp, dn, fs in os.walk(top):
            dn[:] = [d for d in dn if d not in CACHES and not (dp == REPO and d in NOT_THE_REPOSITORY)]
            for f in fs:
                p = os.path.join(dp, f)
                if f.endswith(".pyc") or os.path.islink(p) or not os.path.isfile(p) or os.path.getsize(p) == 0:
                    continue
                try:
                    out.setdefault(sha256(p), os.path.relpath(p, REPO))
                except OSError:
                    continue
                n += 1
                references += bool(re.match(r"datasets/[^/]+/references/", os.path.relpath(p, REPO)))
    return out, n, references


def target_names():
    """The names of the targets and evaluation units of this checkout's datasets: a file named after one would be a reference structure."""
    names = set()
    base = os.path.join(REPO, "datasets")
    for ds in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        try:
            with open(os.path.join(base, ds, "set.json")) as f:
                for t in json.load(f)["targets"]:
                    names.add(t["target"])
                    names.update(u["unit"] for u in t.get("units", []))
        except (OSError, ValueError, KeyError):
            pass
    return names


def read(listing):
    """-> ([every path of the image], {path of a file: checksum})."""
    with open(listing, errors="surrogateescape") as f:
        names, _, sums = f.read().partition("\n==== checksums\n")
    files = {}
    for line in sums.split("\n"):
        m = re.match(r"\\?([0-9a-f]{64})  (.*)$", line)                   # (a leading backslash: sha256sum's mark for a name it had to escape)
        if m:
            files[m.group(2)] = m.group(1)
    return [n for n in names.split("\n") if n], files


def say(what, ok, detail):
    print(f"PROBE {'ok  ' if ok else 'FAIL'} {what}: {detail}", flush=True)


def main(argv):
    if argv == ["--pairs"]:
        for src, dst in TOOLS.items():
            print(src.rstrip("/"), "tools/" + dst.rstrip("/"))
        print(DESCRIPTIONS[0].rstrip("/"), DESCRIPTIONS[1][len("/opt/dfb/"):].rstrip("/"))
        return 0
    if len(argv) != 1:
        sys.exit(__doc__)
    names, files = read(argv[0])
    if len(files) < 1000:
        say("tools", False, f"the list of the image's files is not whole ({len(files)} files)")
        say("descriptions", False, "the list of the image's files is not whole")
        say("examiner", False, "the list of the image's files is not whole")
        return 1

    another = " (the image was built from another state of the code: docker/build.sh)"
    want = tool_files()
    bad = held(want, files, "/opt/dfb/tools/", "file of the repository")
    say("tools", not bad, "; ".join(bad[:6]) + another if bad else f"the {len(want)} files under /opt/dfb/tools are this checkout's, to the byte")
    told = description_files()
    worse = held(told, files, DESCRIPTIONS[1], "file of this checkout's agents/")
    say("descriptions", not worse, "; ".join(worse[:6]) + (f" (and {len(worse) - 6} more)" if len(worse) > 6 else "") + another if worse
        else f"the {len(told)} files under {DESCRIPTIONS[1].rstrip('/')} are this checkout's agent descriptions (agents/), to the byte")

    ours, n_ours, references = checkout()
    allowed = {**want, **told, **{dst: src for src, dst in ALSO.items()}}
    found = [(p, ours[s]) for p, s in sorted(files.items()) if s in ours and not (p in allowed and ours[s] == allowed[p])]
    found = [(p, f) for p, f in found if not (p in allowed and sha256(os.path.join(REPO, allowed[p])) == files[p])]     # (a tool whose text another file has too)
    named = [(what, n) for n in names for what, rx in EXAMINER if re.search(rx, n) and not (what == "an agent description" and n in told)]
    units = target_names()
    named += [("a reference structure", n) for n in names if re.sub(r"\.(pdb|cif|ent)(\.gz)?$", "", os.path.basename(n)) in units]
    if found or named:
        say("examiner", False, "; ".join([f"{p} is {f} of this checkout" for p, f in found[:5]] + [f"{n} is named like {what}" for what, n in named[:5]])
            + (f" (and {len(found) + len(named) - 10} more)" if len(found) + len(named) > 10 else ""))
    else:
        say("examiner", True, f"of the {n_ours} files of this checkout ({references} reference structures among them"
            + ("" if references else ": they are not on this machine, so they were looked for by name only") + f") none is among the {len(files)} files of the image but the "
            f"{len(want)} tools, the {len(told)} files of the agent descriptions and the list of its Python's packages; no file is named like a dataset, a reference "
            "structure, the scorer, the benchmark's code, an agent description outside /opt/dfb/descriptions, a credentials file or a docker client")
    return 0 if not (bad or worse or found or named) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
