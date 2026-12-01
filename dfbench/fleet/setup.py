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
"""This checkout on the native nodes.    dfb fleet setup --nodes FILE [NODE ...]

A native node runs its workers from a checkout of the benchmark (`checkout` in the nodes file; docs/scaling.md). This
command brings the code of THIS checkout to every native node of the file, or to the ones that are named, and makes it
ready there:

    1. pack        the files of this checkout as git sees them: those it holds, as they are in the working directory, and
                   new ones it would add (how many is said). What .gitignore names is never sent: runs, this machine's
                   machine.json, reference structures, the scorer built here. Not results/ either: the copies of the
                   published runs are most of the size, and they are read at home (--all sends them too). With them
                   goes a file BUILD that says which code this is (version, commit).
    2. send        through the node's `run` line, because its `fetch` line copies towards home only: the archive travels
                   as base64 text in pieces of 96,000 characters, each of them inside one command line.
    3. unpack      there, after its checksum was compared, over what the directory holds. A file that an earlier setup
                   brought and this code no longer has is removed; nothing else is. The node keeps what is its own:
                   machine.json, the reference structures, the scorer built there, runs.
    4. make ready  `./dfb setup --yes` there, which says what the machine still lacks to examine runs, and which ways to
                   isolate a session it can use: the sandbox, containers, both or neither
    5. report      per node: what was brought, what `./dfb setup` said, whether the node is ready, and whether sessions
                   can have containers of their own there (or why not). A node is READY when the benchmark's own side
                   has what it needs there and sessions can be isolated at least one way: a node for runs in the
                   sandbox needs no Docker, and is not called "not ready" for having none. The command ends with 1
                   unless every node is ready.

Nothing is brought to a node where a run is under way (its sessions would go on with other code than the run began
with), or whose directory is a git checkout of its own (`git pull` there); --force brings it all the same. A node of
this machine whose checkout is this very directory is only made ready. A docker node has the image instead of a checkout
(docker/README.md says how an image is taken to a machine). The data of a node and its runs are never touched.
"""
import base64
import hashlib
import io
import os
import re
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor

from .. import __version__
from .. import config as C
from . import nodes, remote

# One piece of the archive, in characters of base64 text. The text is one argument of a command line three times over (of
# the node's `run` line here, of the shell that line starts there, of the shell that runs the script), and Linux takes
# no argument longer than 131072 bytes, whatever the length of the whole line. A piece and the few hundred characters
# around it stay well below that, for a `run` line that adds quoting of its own. (A piece of 140,000 characters is not
# started by the kernel at all, "Argument list too long": tests/test_fleet_isolation.py shows it.)
PIECE = 96_000
LEFT_OUT = ("results/",)                             # of what git holds: the copies of the published runs (read at home: `dfb leaderboard results/published`)
READY = 900.0                                        # seconds for the last step on a node: unpacking, and `./dfb setup --yes` (which may copy the scorer out of the image)


def _git(root, *words):
    """One question to git about a checkout. -> its answer; SystemExit when the directory is not a checkout that git knows."""
    try:
        r = subprocess.run(["git", "-C", root, *words], capture_output=True, timeout=120)
    except FileNotFoundError:
        raise SystemExit("`dfb fleet setup` packs the files git holds, and there is no git command on this machine")
    except subprocess.TimeoutExpired:
        raise SystemExit(f"git did not answer within two minutes (git {' '.join(words)})")
    if r.returncode != 0:
        said = (r.stderr.decode(errors="replace").strip().splitlines() or ["git said nothing"])[-1]
        raise SystemExit(f"{root} is not a git checkout ({said}): `dfb fleet setup` packs the files git holds, so that nothing of this machine's own (runs, reference "
                         "structures, settings) is sent. Run it from a clone of the repository.")
    return r.stdout.decode(errors="surrogateescape")


def held(root):
    """The files of a checkout as git sees them. -> ([files, as paths from its top], how many of them are new: files git
    does not hold yet and is not told to pass over, the commit (with "+changes" when the checkout differs from it)).
    The new files are part of the code as it stands (a module that was written and not yet added), and a checkout
    without them would not run; what .gitignore names is a machine's own, and is in no list here."""
    if _git(root, "rev-parse", "--show-prefix").strip():                 # (the files of a directory inside another repository would be that repository's)
        raise SystemExit(f"{root} lies inside another git checkout and is none itself: `dfb fleet setup` packs the files git holds of the benchmark's own repository")
    files = [x for x in _git(root, "ls-files", "-z").split("\0") if x]
    new = [x for x in _git(root, "ls-files", "-z", "--others", "--exclude-standard").split("\0") if x]
    commit = _git(root, "rev-parse", "--short=12", "HEAD").strip() + ("+changes" if _git(root, "status", "--porcelain").strip() else "")
    return sorted(set(files) | set(new)), len(set(new) - set(files)), commit


def pack(root=None, everything=False):
    """This checkout as an archive. -> {"root", "data": the .tgz, "sha256", "files", "left_out": files of LEFT_OUT that
    were not packed, "new": files among the packed ones that git does not hold yet, "commit", "pieces"}.
    A file is packed as it is in the working directory; one that git holds and that is not there (removed, not yet
    committed) is left out, as is a directory git names (the checkout of another repository)."""
    root = os.path.realpath(root or C.ROOT)
    files, new, commit = held(root)
    buf, n, left = io.BytesIO(), 0, 0

    def member(name, size=0):
        m = tarfile.TarInfo(name)
        m.size, m.mode, m.mtime, m.uid, m.gid, m.uname, m.gname = size, 0o644, int(time.time()), 0, 0, "", ""       # no account of this machine goes with the files
        return m

    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.GNU_FORMAT) as tar:
        for rel in sorted(files):
            if not everything and rel.startswith(LEFT_OUT):
                left += 1
                continue
            p = os.path.join(root, rel)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            m = member(rel, st.st_size)
            m.mtime = int(st.st_mtime)
            if os.path.islink(p):
                m.type, m.linkname, m.size = tarfile.SYMTYPE, os.readlink(p), 0
                tar.addfile(m)
            elif os.path.isfile(p):
                m.mode = 0o755 if st.st_mode & 0o100 else 0o644
                with open(p, "rb") as f:
                    content = f.read()                                   # (read first: a file that is being written has the size it has now)
                m.size = len(content)
                tar.addfile(m, io.BytesIO(content))
            else:
                continue
            n += 1
        build = f"version {__version__}\ncommit {commit}\n".encode()     # what run.code_version() reads on the node, which has no git to ask (the image's BUILD says the same)
        tar.addfile(member("BUILD", len(build)), io.BytesIO(build))
    data = buf.getvalue()
    return dict(root=root, data=data, sha256=hashlib.sha256(data).hexdigest(), files=n + 1, left_out=left, new=new, commit=commit, pieces=pieces(data))


def pieces(data, size=PIECE):
    """An archive as base64 text in pieces of at most `size` characters."""
    text = base64.b64encode(data).decode("ascii")
    return [text[i:i + size] for i in range(0, len(text), size)] or [""]


def _said(a):
    """What `./dfb setup --yes` printed on a node, and how it ended: -> ([lines], exit code or None when it did not get that far)."""
    lines, inside, code = [], False, None
    for line in a.out.splitlines():
        if line.startswith("__dfb_setup_begins="):
            inside = True
        elif line.startswith("__dfb_setup="):
            inside, code = False, int(line.split("=", 1)[1]) if line.split("=", 1)[1].strip().isdigit() else None
        elif inside and line.strip():
            lines.append(line.rstrip())
    return lines, code


WAY = re.compile(r"(sandbox|container) isolation: (possible|not possible)(?: \((.*)\))?")      # the lines `dfb setup` ends with (dfbench/setup.py: line())


def ways(lines, code):
    """What `./dfb setup --yes` said of a machine. -> (does the benchmark's own side have what it needs there?, {"sandbox":
    (can sessions be isolated in the sandbox there?, what is there or why not), "container": (in containers of their own?, ...)}).
    It ends with 0 when the benchmark's own side has what it needs, whatever the sessions run in, and its last lines say,
    one each in a fixed form, which ways to isolate a session can be used.
    The form of the command before that is read too. It had no such lines and ended with 1 also where only Docker or the
    session image was missing, which a node for runs in the sandbox never has: every such node was called "not ready".
    There the rows say it (`MISSING what  detail`), and nothing says whether the sandbox way can be used: no "sandbox"."""
    said = {}
    for text in lines:
        m = WAY.fullmatch(text.strip())
        if m:
            said[m.group(1)] = (m.group(2) == "possible", m.group(3) or "")
    if said:
        return code == 0, said
    missing = [" ".join(text.split()[1:]) for text in lines if text.startswith("MISSING")]
    theirs = [x for x in missing if x.startswith(("docker", "the session image"))]       # what only sessions in containers need
    own = code == 0 or (code is not None and bool(missing) and theirs == missing)
    return own, {"container": (code == 0, "; ".join(theirs) or ("everything is there" if code == 0 else "not said"))}


def _refused(node, a):
    """Why a node did not let a checkout be brought (the answer to remote.unpack_begin), in words."""
    m = remote.marks(a.out)
    if a.ok is False and a.code == remote.UNDER_WAY:
        return f"{remote.WHY[a.code]} ({', '.join(sorted(set(m.get('busy', '').split()))) or 'in its runs directory'}); --force brings the code all the same"
    if a.ok is False and a.code == remote.OWN_GIT:
        return f"{remote.WHY[a.code]}; --force writes over it all the same"
    if a.ok is False and a.code == remote.NO_TOOLS:
        return f"the node has no `{m.get('lacks') or '?'}` (bringing a checkout needs base64, tar, gzip, sha256sum, flock, comm, sort and awk there)"
    if a.ok is False and a.code == remote.NO_DIRECTORY:
        return f"the directory cannot be made, or the account there may not write it" + (f" ({remote.tail(a.err)})" if remote.tail(a.err) else "")
    return remote.why(a)


def bring(node, archive, force=False):
    """Bring the archive to one native node and make the checkout ready there (steps 2 to 4 at the top of this file).
    -> {"node", "ok": the node is ready (the benchmark's own side has what it needs there, and sessions can be isolated
    at least one way), "brought", "why", "files", "pieces", "setup": the exit code of `./dfb setup --yes` (None: it was
    not run), "said": what it printed, "ways": {"sandbox" / "container": (can sessions be isolated so there?, what is
    there or why not)}}."""
    out = dict(node=node["name"], ok=False, brought=False, why="", files=None, pieces=0, setup=None, said=[], ways={})
    if node["run"] == "local" and os.path.realpath(os.path.expanduser(node["checkout"])) == archive["root"]:
        a = remote.ask(node, remote.ready(node), READY)                  # this very directory: there is nothing to bring, and nothing of it is written over
        out["own"] = True
    else:
        tag = f"{os.getpid()}.{time.time_ns()}"
        a = remote.ask(node, remote.unpack_begin(node, tag, force))
        if a.ok is not True:
            out["why"] = _refused(node, a)
            return out
        for k, text in enumerate(archive["pieces"]):
            for _ in range(3):                                           # a piece whose answer did not come is sent again: it takes the place of the first
                a = remote.ask(node, remote.unpack_piece(node, tag, k, text))
                if a.ok is not None:
                    break
            if a.ok is not True:
                remote.ask(node, remote.unpack_drop(node, tag))
                out["why"] = f"piece {k + 1} of {len(archive['pieces'])} did not get there: {remote.why(a)}"
                return out
            out["pieces"] = k + 1
        a = remote.ask(node, remote.unpack_end(node, tag, archive["sha256"], len(archive["pieces"])), READY)
        if a.ok is None:
            remote.ask(node, remote.unpack_drop(node, tag))
    m = remote.marks(a.out)
    out["brought"] = "files" in m
    out["files"] = int(m["files"]) if m.get("files", "").isdigit() else None
    out["said"], out["setup"] = _said(a)
    if out["setup"] is None:
        out["why"] = remote.why(a) if a.ok is not True else "`./dfb setup --yes` there did not say how it ended"
        return out
    own, out["ways"] = ways(out["said"], out["setup"])
    usable = [way for way, (possible, _) in out["ways"].items() if possible]
    # (The earlier form of the command does not say whether the sandbox way can be used: with the benchmark's own side in
    # order, such a node is taken as ready for it.)
    out["ok"] = own and (bool(usable) or "sandbox" not in out["ways"])
    if not own:
        out["why"] = f"`./dfb setup --yes` there ended with {out['setup']}: the benchmark's own side lacks something there"
    elif not out["ok"]:
        out["why"] = "sessions can be isolated neither in the sandbox nor in containers there"
    return out


def chosen(cfg, names):
    """The nodes a command line means: the named ones, or every native node of the file."""
    if not names:
        some = [n for n in cfg["nodes"] if n["mode"] == "native"]
        if not some:
            raise SystemExit(f"{cfg['path']} has no native node: there is no checkout to bring (a docker node has the image; docker/README.md)")
        return some
    out = []
    for name in names:
        node = nodes.find(cfg, name)
        if node is None:
            raise SystemExit(f"{cfg['path']} has no node {name} (it has: {', '.join(n['name'] for n in cfg['nodes'])})")
        if node["mode"] != "native":
            raise SystemExit(f"{name} is a docker node: its workers run in the image {node['image']}, not from a checkout "
                             "(docker/README.md says how an image is taken to a machine)")
        out.append(node)
    return out


def run(nodes_file, names=(), everything=False, force=False, dry=False, say=print):
    """`dfb fleet setup`: -> 0 when every chosen node has the checkout and is ready (bring: "ok"), else 1."""
    cfg = nodes.load(nodes_file)
    some = chosen(cfg, list(names))
    archive = pack(everything=everything)
    say(f"this checkout: {archive['files']} files, {len(archive['data']) / 1e3:.0f} kB packed, in {len(archive['pieces'])} pieces (dfb {__version__}, commit {archive['commit']})"
        + (f"; {archive['left_out']} files of {', '.join(LEFT_OUT)} are not sent (--all sends them)" if archive["left_out"] else ""))
    if archive["new"]:
        say(f"{archive['new']} of these files are new: git does not hold them yet (`git status` names them). They are sent with the rest, as part of the code as it stands here")
    if dry:
        for node in some:
            say(f"{node['name']}: would be brought to {node['checkout']} through `{node['run']}`, and `./dfb setup --yes` run there")
        return 0
    with ThreadPoolExecutor(max(1, int(cfg["fleet"]["parallel"]))) as ex:
        results = list(ex.map(lambda node: bring(node, archive, force), some))
    remote.end_all()
    for node, r in zip(some, results):
        if r.get("own"):
            head = f"{r['node']}: its checkout is this one ({node['checkout']}): nothing to bring"
        elif r["brought"]:
            head = f"{r['node']}: this checkout is there now, in {node['checkout']} ({r['files']} files, {r['pieces']} pieces)"
        else:
            head = f"{r['node']}: NOT brought to {node['checkout']}: {r['why']}"
        say(head)
        if r["setup"] is not None:
            say(f"    ./dfb setup --yes there: {'ready' if r['ok'] else 'NOT ready: ' + r['why']}")
            for way in ("sandbox", "container"):                         # the two verdicts first, then everything it printed besides
                if way in r["ways"]:
                    possible, what = r["ways"][way]
                    say(f"    {way} isolation: {'possible' if possible else 'not possible'}" + (f" ({what})" if what else ""))
            for line in r["said"]:
                if not WAY.fullmatch(line.strip()):
                    say(f"      {line}")
        elif r["brought"] or r.get("own"):
            say(f"    ./dfb setup --yes there: {r['why']}")
    ready = [r for r in results if r["ok"]]
    can = lambda way: sum(1 for r in ready if r["ways"].get(way, (False, ""))[0])      # noqa: E731
    say("")
    say(f"{len(ready)} of {len(results)} nodes are ready" + ("" if len(ready) == len(results) else ": " + ", ".join(r["node"] for r in results if not r["ok"]) + " not")
        + (f"; sessions can be isolated in the sandbox on {can('sandbox')} of the ready ones, in containers of their own on {can('container')}" if ready else "")
        + f". `dfb fleet check --nodes {nodes_file}` says what each node can run.")
    return 0 if len(ready) == len(results) else 1
