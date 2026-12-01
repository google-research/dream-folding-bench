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
"""Bringing a finished run home.

    result = bring(node, name, home, expect, full=False, incoming=DIR, aside=DIR, limit=3600, arrivals=DIR)

    1. pack the run on its node (tar; pigz when the node has it) and take the archive's checksum there
    2. copy the archive home (the node's `fetch` line)
    3. compare: the checksum of what arrived with the one the node gave
    4. unpack BESIDE what is at home, never over it
    5. verify the run itself: it is the test that was asked for, it has its summary, and units.jsonl has every evaluation
       unit of the targets the run was to fold, each once. An archive can be whole and the run in it not.
    6. put it in its place. What was at home under that name is kept: moved to `aside`. That the run is in its place,
       and from which node it came, is written down (`arrivals`) before the node is asked for anything more.
    7. then remove the archive on the node, and, only if the node says `remove_after_collect = true`, the run.

A step that fails ends there: nothing at home is touched before step 6, nothing on the node is removed before step 7 (the
archive the node made is the fleet's own and is removed after a good copy). -> {"ok", "why", "answered", "units", ...}.
`answered` is False when the node gave no answer: that is no failure of the run, and is tried again without counting.
A copy that failed (step 2) is of that kind when the node gives no answer to a short question right after it.

A bring that was cut between steps 6 and 7 (its scheduler was killed) is taken up by the next one of the same run: it
finds the note of step 6, verifies the copy at home, and does step 7 alone. Without the note the run counted as home
because it was whole there (scheduler.came_home), and its node was never asked again: the archive stayed on the node,
and so did the run where it was to be removed. The bring that is taken up is the one the note is of, also where a
fuller copy is asked for by now: no other copy is fetched in the same go ("mode" in the result says which one is
home), the run stays on its node, and the fuller copy is sent for like that of any run that is home (the scheduler
does: collections). Fetched in its place, with the note forgotten first, a copy that failed once left nothing to say
that step 7 was still to do: the run was taken as found at home, the fuller copy was dropped without a word, and the
archive and the run stayed on the node.

A run whose node writes straight into the home directory is not copied: it is verified where it is, and never removed.
That is a node of this machine (transport "local", the same directory), and a node behind a transport whose runs
directory is the home directory on a file system both mount: the archive such a node has just made lies in the home
directory's own `.outbox`, and by that it is known.
"""
import hashlib
import json
import os
import shutil
import tarfile
import time

from . import remote


def checksum(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(d, expect):
    """Is the run in this directory whole, and the run that was asked for? expect = {"units": [unit ids], "targets":
    [target ids], "head": what its run.json must say}. -> (ok, why not, number of unit lines)."""
    try:
        with open(os.path.join(d, "run.json")) as f:
            head = json.load(f)
    except (OSError, ValueError) as ex:
        return False, f"its run.json cannot be read ({ex})", 0
    for k, v in (expect.get("head") or {}).items():
        there = head.get(k, head.get("target_set") if k == "dataset" else None)
        if there is None:                                                # a run made by an earlier form of the code does not say it
            continue
        if (float(there) != float(v)) if k == "minutes" else (there != v):
            return False, f"it is another test under the same name ({k}: {there!r} there, {v!r} asked for)", 0
    if not os.path.isfile(os.path.join(d, "summary.json")):
        return False, "it has no summary.json: it did not finish", 0
    try:
        with open(os.path.join(d, "units.jsonl")) as f:
            rows = [json.loads(x) for x in f if x.strip()]
    except (OSError, ValueError) as ex:
        return False, f"its units.jsonl cannot be read ({ex})", 0
    units = [r.get("unit") for r in rows]
    want = list(expect["units"])
    if sorted(map(str, units)) != sorted(map(str, want)) or {r.get("target") for r in rows} != set(expect["targets"]):
        lacking, twice, stray = sorted(set(want) - set(units)), sorted({u for u in units if units.count(u) > 1}), sorted(set(map(str, units)) - set(map(str, want)))
        return False, (f"{len(rows)} lines in units.jsonl, {len(want)} evaluation units to score"
                       + (f"; missing: {', '.join(map(str, lacking[:6]))}{' ...' if len(lacking) > 6 else ''}" if lacking else "")
                       + (f"; more than once: {', '.join(map(str, twice[:6]))}" if twice else "") + (f"; not of this run: {', '.join(stray[:6])}" if stray else "")), len(rows)
    return True, "", len(rows)


def _members(tar, into):
    """The members of an archive that are what a run consists of: files, directories and links whose names stay inside
    the directory they are unpacked into. Anything else in an archive is a reason not to unpack it."""
    root = os.path.realpath(into)
    for m in tar:
        where = os.path.realpath(os.path.join(root, m.name))
        if os.path.isabs(m.name) or not (where == root or where.startswith(root + os.sep)):
            raise tarfile.TarError(f"the archive holds a path outside the run: {m.name!r}")
        if not (m.isfile() or m.isdir() or m.issym() or m.islnk()):
            raise tarfile.TarError(f"the archive holds something that is neither file, directory nor link: {m.name!r}")
        m.mode |= 0o700 if m.isdir() else 0o600                         # a session may leave a directory nobody may write: at home its owner can always read and remove it
        yield m


def unpack(archive, into):
    """Unpack a run's archive into an empty directory. Links are kept as links and never followed (a session's working
    directory has links to the data of its node)."""
    os.makedirs(into)
    with tarfile.open(archive, "r:gz") as t:
        if hasattr(tarfile, "tar_filter"):
            t.extractall(into, members=_members(t, into), filter="tar")
        else:                                                            # a Python before the filters: the check above is the whole of it
            t.extractall(into, members=_members(t, into))


def in_place(node, home):
    """Does this node write its runs straight into the home directory?"""
    return node["run"] == "local" and os.path.realpath(os.path.expanduser(node["runs"])) == os.path.realpath(home)


def landed(arrivals, name, node):
    """What a bring wrote down when it had put this run in its place at home (step 6), where it was brought from this
    node and that bring did not come to its end: -> what it had to report by then, or None."""
    try:
        with open(os.path.join(arrivals, name + ".json")) as f:
            note = json.load(f)
    except (OSError, ValueError):
        return None
    return note if isinstance(note, dict) and note.get("node") == node and note.get("ok") is True else None


def _forget(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _leave(node, name, limit, note, fuller, res):
    """Step 7 of bring, for a run that is in its place at home. res: what bring has to report of it so far; -> the same
    with "removed", "not_removed" (why the run is still on the node) and "archive_left" (why its archive may be)."""
    removed, not_removed, left = False, None, None
    if node["remove_after_collect"] and not (res["mode"] == "light" and fuller is not None and fuller()):
        gone = remote.ask(node, remote.remove(node, name), limit)
        removed = gone.ok is True
        not_removed = None if removed else remote.why(gone)              # (files of another account that this one may not remove: said, not passed over)
    else:
        gone = remote.ask(node, remote.remove(node, name, archives_only=True))
        left = None if gone.ok is True else remote.why(gone)             # (said too: passed over, a node that was silent at that moment kept the archive without a word)
    _forget(note)
    return dict(res, removed=removed, not_removed=not_removed, archive_left=left)


def bring(node, name, home, expect, full=False, incoming=None, aside=None, limit=3600.0, arrivals=None, fuller=None):
    """Bring one finished run home (the steps at the top of this file). -> {"ok": bool, "why", "answered", "units",
    "sha256", "bytes", "mode": "light" | "full" | "in place", "removed": the run is gone from the node, "aside": where
    what was at home under that name is now, "no_worker_log": the node could not put what the worker printed into the
    run, "archive_left": why the archive may still be on the node}. "mode" is "light" also where `full` was asked for
    and a bring that was cut is taken up (below): the fuller copy is then still to be sent for.
    fuller: asked before the run of a light copy is removed on its node: is the fuller copy wanted by now (`dfb fleet
    collect --full`, asked for while this one was on its way)? Then the run stays there to be fetched. Not asked, the
    run was removed, and the copy that had been asked for could never be had."""
    dest = os.path.join(home, name)
    if in_place(node, home):
        ok, why, n = verify(dest, expect)
        return dict(ok=ok, why="" if ok else "the run is not whole: " + why, answered=True, units=n, mode="in place", removed=False)
    arrivals = arrivals or os.path.join(home, ".fleet", "arrivals")
    note = os.path.join(arrivals, name + ".json")
    was = landed(arrivals, name, node["name"])
    if was:
        ok, why, n = verify(dest, expect)
        if ok:
            # The bring the note is of, taken to its end. Where its copy holds less than is asked for now, the run stays on
            # the node (as for a fuller copy asked for while the lighter one was on its way), and the caller sends for
            # the fuller one: the result says which copy is home.
            return _leave(node, name, limit, note, (lambda: True) if full else fuller, dict(was, units=n))
    _forget(note)
    a = remote.ask(node, remote.pack(node, name, full), limit)
    if a.ok is not True:
        return dict(ok=False, answered=a.ok is not None, why="packing on the node: " + remote.why(a))
    m = remote.marks(a.out)
    sha, src = m.get("sha256", ""), m.get("path", "")
    size = int(m["bytes"]) if m.get("bytes", "").isdigit() else 0
    if len(sha) != 64 or not src:
        return dict(ok=False, answered=True, why="packing on the node gave no checksum: " + remote.tail(a.out + a.err))
    # The archive the node has just made, seen from here: its runs directory IS the home directory (a file system both
    # mount, behind a transport). Brought home like any other, the run's own directory was moved aside for the lighter
    # copy of itself; and with remove_after_collect that copy was then removed "on the node", which is here.
    same = os.path.join(home, remote.OUTBOX, os.path.basename(src))
    if os.path.isfile(same) and checksum(same) == sha:
        ok, why, n = verify(dest, expect)
        remote.ask(node, remote.remove(node, name, archives_only=True))
        return dict(ok=ok, why="" if ok else "the run is not whole: " + why, answered=True, units=n, mode="in place", removed=False)
    incoming = incoming or os.path.join(home, ".fleet", "incoming")
    os.makedirs(incoming, exist_ok=True)
    tag = f"{name}.{os.getpid()}.{time.time_ns()}"                        # this attempt's own names: an earlier one that was cut short is not in the way
    archive, box = os.path.join(incoming, tag + ".tgz"), os.path.join(incoming, tag)
    moved = None
    try:
        ok, why = remote.fetch(node, src, archive, limit)
        if not ok:
            # A copy that failed: was it the node that could not be reached? It answered the packing a moment ago, so it is
            # asked a short question. With no answer it has said nothing, and the copy is tried again without counting:
            # a copy cut because its node went away was counted against the run like one the node had refused.
            there = ok is not None and remote.ask(node, "true").ok is not None
            return dict(ok=False, answered=there, why="copying the archive home: " + (why or "the copy failed"))
        if checksum(archive) != sha:
            return dict(ok=False, answered=True, why=f"the archive that arrived is not the one the node packed: {os.path.getsize(archive)} bytes here, {size} there; "
                                                     "the checksums differ. Nothing was unpacked.")
        try:
            unpack(archive, box)
        except (tarfile.TarError, OSError, EOFError) as ex:
            return dict(ok=False, answered=True, why=f"the archive could not be unpacked ({ex})")
        inside = os.path.join(box, name)
        if os.listdir(box) != [name] or os.path.islink(inside) or not os.path.isdir(inside):
            return dict(ok=False, answered=True, why="the archive does not hold the run's directory and nothing else")
        ok, why, n = verify(inside, expect)
        if not ok:
            return dict(ok=False, answered=True, units=n, why="the run that arrived is not whole: " + why)
        if os.path.lexists(dest):                                        # never over what is there, and never beside it under a name that looks like a run
            os.makedirs(aside or os.path.join(home, ".fleet", "aside"), exist_ok=True)
            moved = os.path.join(aside or os.path.join(home, ".fleet", "aside"), f"{name}.before_{time.strftime('%Y%m%dT%H%M%S')}_{time.time_ns() % 1000000}")
            shutil.move(dest, moved)
        shutil.move(inside, dest)
        res = dict(ok=True, why="", answered=True, units=n, sha256=sha, bytes=size, mode="full" if full else "light", aside=moved, node=node["name"],
                   no_worker_log=bool(m.get("nolog")))                   # (what the worker printed could not be written into the run's directory on the node: remote.pack)
        try:                                                             # (a note that cannot be written fails no run that is home: a scheduler that comes later takes it as found there)
            os.makedirs(arrivals, exist_ok=True)
            with open(note + ".tmp", "w") as f:
                json.dump(res, f)
            os.replace(note + ".tmp", note)
        except OSError:
            pass
    finally:
        shutil.rmtree(box, ignore_errors=True)
        _forget(archive)
    return _leave(node, name, limit, note, fuller, res)
