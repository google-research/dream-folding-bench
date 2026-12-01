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
"""Are the data of a dataset on this machine, complete, the published versions, and READABLE BY THE ACCOUNT THAT RUNS THE SESSIONS?

    scripts/data/check_data.py                                   every dataset, open-book setting
    scripts/data/check_data.py --dataset casp16 --setting sequence-only
    scripts/data/check_data.py --dataset casp16 --uid 1001:1001  ... readable by another account (the one a container is started as)
    scripts/data/check_data.py --dataset casp16 --thorough       every structure file of every view, files the list does not name, the list by checksum (minutes)
    scripts/data/check_data.py --dataset casp12 --checksums      the SHA-256 of every sequence database file (hours for the BFD)

Says, file by file, what a session of that dataset and setting is given and where it must be on this machine (the
place comes from this machine's settings: machine.json, the environment, DFB_DATA; `dfb doctor` prints them), and for
each file one of

    ok           there, of the published size, readable
    MISSING      not there
    UNREADABLE   there, but the account cannot read it (or cannot enter a directory on the way to it)
    DIFFERS      there, but not the file of the published results (another size or checksum); a view that holds an entry of
                 its own date or later, a number of entries more than 1 % from the published view's (fewer: a mirror
                 that was not complete), or, with --thorough, a file its list does not name
    LINK         a link that leads out of its directory: a session cannot follow it (its sandbox opens the directory, not the target)
    note         differs from the published data in a way that is expected (a view made later, with the few entries less
                 that the archive has withdrawn since: docs/data.md, "Fidelity")

Why readability: a session runs under the account that started the run and, inside its sandbox, reads the data
directly. The BFD archive unpacks with four files that only their owner can read; under another account every search
of that database failed and the session went on without it. Runs were lost that way. Run this under the account that
will start the runs. For the account of a container (`docker run --user UID:GID`) or any other give --uid: the answer
is then worked out from owner, group and permission bits of the file and of every directory above it (not from
access control lists).

The exit code is 0 when nothing is MISSING, UNREADABLE, DIFFERS or LINK. Nothing is changed.
"""
import argparse
import grp
import hashlib
import json
import os
import pwd
import re
import stat
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
VIEW_FILES = ("README.txt", "entries.tsv", "pdb_seqres.fasta", "pdb_seqres_nr.fasta")
# A view made later than the published one of its date has lost the entries the archive has withdrawn since, and gained
# next to none: few, and this share of the published entries leaves room for years of them. Further apart, it is not that
# view with a few entries less: it was cut from a mirror that was not complete (its sessions search a part of the PDB), or
# not by the rule.
APART = 0.01


class Checker:
    """Collects the rows; answers whether the account in question can read a file."""

    def __init__(self, uid=None, gids=None):
        self.me = uid is None                                            # the account of this process: ask the system itself
        self.uid = os.getuid() if uid is None else uid
        self.gids = set(os.getgroups()) | {os.getgid()} if uid is None else set(gids or [])
        self.rows, self.bad, self.notes = [], 0, 0
        self._dirs, self.given = {}, set()                              # given: the directories a session is given (a database, a view)

    def who(self):
        try:
            name = pwd.getpwuid(self.uid).pw_name
        except KeyError:
            name = "a user without a name here"
        return f"{name} (uid {self.uid}; groups {', '.join(map(str, sorted(self.gids))) or 'none'})"

    def add(self, state, what, detail=""):
        self.rows.append((state, what, detail))
        self.bad += state in ("MISSING", "UNREADABLE", "DIFFERS", "LINK")
        self.notes += state == "note"
        print(f"  {state:11s} {what}" + (f"   {detail}" if detail else ""), flush=True)

    def _bits(self, st, want):
        """Do the permission bits give this user `want` (stat.S_IROTH for reading, stat.S_IXOTH for entering)?"""
        if self.uid == 0:
            return True
        shift = 6 if st.st_uid == self.uid else 3 if st.st_gid in self.gids else 0
        return bool(st.st_mode & (want << shift))

    def enter(self, d):
        """'' if the account can enter the directory `d` and every directory above it, and can list those a session is
        given (self.given) and what lies below them; else what stops it. The directories above the data are only passed
        through, which takes the search bit alone: a home directory of mode 711 hides nothing from a session."""
        d = os.path.abspath(d)
        if d not in self._dirs:
            why = ""
            parent = os.path.dirname(d)
            if parent != d:
                why = self.enter(parent)
            if not why:
                listed = any(d == g or d.startswith(g + os.sep) for g in self.given)
                try:
                    st = os.stat(d)
                    who = "" if self.me else f", owner {st.st_uid}:{st.st_gid}"
                    if not (os.access(d, os.X_OK) if self.me else self._bits(st, stat.S_IXOTH)):
                        why = f"directory {d} ({stat.filemode(st.st_mode)}{who}) cannot be entered"
                    elif listed and not (os.access(d, os.R_OK) if self.me else self._bits(st, stat.S_IROTH)):
                        why = f"directory {d} ({stat.filemode(st.st_mode)}{who}) cannot be listed"
                except OSError as ex:
                    why = f"directory {d}: {ex.strerror}"
            self._dirs[d] = why
        return self._dirs[d]

    def read(self, path, whole_check=True):
        """'' if the account can read the file, else why not. For the account of this process the file is opened and its
        first and last bytes are read; for another one the permission bits decide."""
        why = self.enter(os.path.dirname(path))
        if why:
            return why
        try:
            st = os.stat(path)
        except OSError as ex:
            return ex.strerror
        if not self.me:
            return "" if self._bits(st, stat.S_IROTH) else f"mode {stat.filemode(st.st_mode)}, owner {st.st_uid}:{st.st_gid}: only its owner" + (" and group" if st.st_mode & 0o040 else "") + " may read it"
        try:
            with open(path, "rb") as f:
                f.read(65536)
                if whole_check and st.st_size > 131072:
                    f.seek(st.st_size - 65536)
                    f.read(65536)
        except OSError as ex:
            return f"mode {stat.filemode(st.st_mode)}, owner {st.st_uid}:{st.st_gid}: {ex.strerror}"
        return ""


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def check_seqdb(c, name, place, key, db, checksums):
    print(f"\nsequence database {name}   in a session: seqdb/{name}/   here: {place}   (setting {key}; {db['about'] if db else 'not in scripts/data/seqdb.json'})")
    if not os.path.isdir(place):
        c.add("MISSING", place, "the directory is not there: scripts/data/get_seqdb.py " + name)
        return
    c.given.add(os.path.abspath(place))
    why = c.enter(place)
    if why:
        c.add("UNREADABLE", place, why + ": chmod a+rx the data directories, a+x those above them")
        return
    real = os.path.realpath(place)
    for n in sorted(os.listdir(place)):                                  # a link out of the directory, whatever it is called
        p = os.path.join(place, n)
        if os.path.islink(p) and os.path.commonpath([real, os.path.realpath(p)]) != real:
            c.add("LINK", n, f"-> {os.path.realpath(p)}: put the file itself into {place}")
    if not db:
        for n in sorted(os.listdir(place)):
            why = c.read(os.path.join(place, n))
            c.add("UNREADABLE" if why else "ok", n, why)
        return
    for group, needed in (("files", True), ("more", False)):
        for n, (size, digest) in db.get(group, {}).items():
            p = os.path.join(place, n)
            if not os.path.isfile(p):
                c.add("MISSING" if needed else "note", n, "" if needed else "not there; the archive brings it, a search does not read it")
                continue
            why = c.read(p)
            if why:
                c.add("UNREADABLE", n, why + f":  chmod a+r {shlex_quote(p)}")
                continue
            have = os.path.getsize(p)
            if size is not None and have != size:
                c.add("DIFFERS", n, f"{have:,} bytes; the published file has {size:,}")
            elif checksums and digest and sha256(p) != digest:
                c.add("DIFFERS", n, f"its SHA-256 is not {digest}")
            else:
                c.add("ok", n, f"{have:,} bytes" + (", SHA-256 as published" if checksums and digest else ""))
    for n, target in db.get("links", {}).items():
        p = os.path.join(place, n)
        if not os.path.exists(p):
            c.add("note", n, f"the link to {target} is not there; the archive brings it, hhblits 3 does not read it")


def shlex_quote(p):
    return "'" + p.replace("'", "'\\''") + "'"


def published_views(path):
    out = {}
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        for line in f:
            r = dict(zip(head, line.rstrip("\n").split("\t")))
            out[r["date"]] = r
    return out


def unnamed(d, entries):
    """What lies in the view `d` and is not part of it: a structure file that entries.tsv does not name, anything else in
    mmCIF/, anything beside it but the four text files. The other checks go by the list; a session reads the directory."""
    named, more = {e[2] for e in entries}, []
    for n in sorted(os.listdir(d)):
        if n != "mmCIF":
            more += [] if n in VIEW_FILES else [n]
            continue
        for xx in sorted(os.listdir(os.path.join(d, n))):
            sub = os.path.join(d, n, xx)
            more += [f"mmCIF/{xx}/{f}" for f in sorted(os.listdir(sub)) if f"mmCIF/{xx}/{f}" not in named] if os.path.isdir(sub) else [f"mmCIF/{xx}"]
    return more


def check_view(c, root, date, published, thorough, seen):
    d = os.path.join(root, date)
    if not os.path.isdir(d):
        c.add("MISSING", date, f"{d} is not there: scripts/data/make_pdb_views.py")
        return
    c.given.add(os.path.abspath(d))
    why = c.enter(d)
    if why:
        c.add("UNREADABLE", date, why)
        return
    for n in VIEW_FILES:
        p = os.path.join(d, n)
        if not os.path.isfile(p):
            c.add("MISSING", f"{date}/{n}")
            return
        why = c.read(p)
        if why:
            c.add("UNREADABLE", f"{date}/{n}", why)
            return
    with open(os.path.join(d, "entries.tsv"), "rb") as f:
        data = f.read()
    entries = [line.split("\t") for line in data.decode().splitlines()]
    late = [e[0] for e in entries if e[1] >= date]
    if late:                                                             # the one thing a view must never hold
        c.add("DIFFERS", date, f"{len(late)} entries released on or after {date} are in the view (e.g. {late[0]}): this is not the view of that date")
        return
    text = open(os.path.join(d, "README.txt")).read()
    m = re.search(r"\((\d+) chains\)", text), re.search(r"\((\d+) distinct sequences\)", text)
    chains, distinct = (int(x.group(1)) if x else None for x in m)
    # structure files: all of them with --thorough, else about two hundred spread over the list; a file seen in another view
    # (the views share their files as hard links) is not looked at again
    step = 1 if thorough else max(1, len(entries) // 200)
    looked = missing = 0
    for e in entries[::step] + entries[-1:]:
        p = os.path.join(d, e[2])
        try:
            st = os.lstat(p)
        except OSError:
            missing += 1
            if missing == 1:
                c.add("MISSING", f"{date}/{e[2]}", "named in entries.tsv")
            continue
        if stat.S_ISLNK(st.st_mode):
            c.add("LINK", f"{date}/{e[2]}", f"-> {os.path.realpath(p)}: a view holds hard links or copies, never symbolic links (a session cannot follow them)")
            return
        if (st.st_dev, st.st_ino) in seen:
            continue
        seen.add((st.st_dev, st.st_ino))
        looked += 1
        why = c.read(p, whole_check=False) if looked <= 50 or not c.me else ("" if os.access(p, os.R_OK) else "permission denied")
        if why:
            c.add("UNREADABLE", f"{date}/{e[2]}", why + ":  chmod -R a+rX on the mirror")
            return
    if missing:
        c.add("MISSING", date, f"{missing} structure files named in entries.tsv are not there")
        return
    more = unnamed(d, entries) if thorough else []
    if more:
        c.add("DIFFERS", date, f"{len(more)} files lie in the view that are not part of it (e.g. {more[0]}): entries.tsv does not name them, and a session can read them")
        return
    pub = published.get(date)
    here = f"{len(entries)} entries, {chains} chains, {distinct} distinct sequences"
    if not pub:
        c.add("ok", date, here + "; no published view of this date to compare with")
        return
    counts = (int(pub["entries"]), int(pub["chains"]), int(pub["distinct_sequences"]))
    there = f"; the published view has {pub['entries']} entries, {pub['chains']} chains, {pub['distinct_sequences']} distinct sequences"
    if (len(entries), chains, distinct) == counts and (not thorough or hashlib.sha256(data).hexdigest() == pub["sha256_of_entries_tsv"]):
        c.add("ok", date, here + ": as published" + (", the list of entries identical" if thorough else ""))
    elif len(entries) > (1 + APART) * counts[0]:
        c.add("DIFFERS", date, here + there + f": more than {100 + APART * 100:.0f} % of its entries. A view made later has lost the entries withdrawn since and gained "
              "next to none: this one was not made by the rule from the archive (scripts/data/make_pdb_views.py)")
    elif len(entries) < (1 - APART) * counts[0]:
        c.add("DIFFERS", date, here + there + f": fewer than {100 - APART * 100:.0f} % of its entries. The mirror the view was made from was not complete: "
              "scripts/data/mirror_pdb.py until no directory FAILED, then remove the view and make it again")
    else:
        c.add("note", date, here + there + ("" if (len(entries), chains, distinct) != counts else " (the same counts, another list of entries)"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--dataset", action="append", default=[], help="the dataset (default: every dataset; may be given more than once)")
    ap.add_argument("--setting", default="open-book", choices=("open-book", "closed-book", "sequence-only"), help="default: %(default)s")
    ap.add_argument("--uid", default=None, metavar="UID[:GID[,GID...]]", help="check for this account instead of the one that runs the command (numbers, or names known here)")
    ap.add_argument("--thorough", action="store_true", help="every structure file of every view, files that its list does not name, and the list of entries by checksum")
    ap.add_argument("--checksums", action="store_true", help="the SHA-256 of every sequence database file (slow)")
    ap.add_argument("--table", default=os.path.join(HERE, "seqdb.json"), help=argparse.SUPPRESS)      # another table of databases, for tests
    ap.add_argument("--published", default=os.path.join(HERE, "pdb_views_published.tsv"), help=argparse.SUPPRESS)      # another table of published views, for tests
    a = ap.parse_args(argv)
    sys.path.insert(0, ROOT)
    from dfbench import config as C
    from dfbench import datasets

    uid = gids = None
    if a.uid:
        u, _, g = a.uid.partition(":")
        try:
            uid = int(u) if u.isdigit() else pwd.getpwnam(u).pw_uid
            gids = [int(x) if x.isdigit() else grp.getgrnam(x).gr_gid for x in g.split(",") if x]
        except KeyError as ex:
            raise SystemExit(f"--uid: {ex.args[0]}")
        if not gids:                                                     # the groups this machine knows for that user
            try:
                pw = pwd.getpwuid(uid)
                gids = [pw.pw_gid] + [x.gr_gid for x in grp.getgrall() if pw.pw_name in x.gr_mem]
            except KeyError:
                gids = [uid]
    c = Checker(uid, gids)
    names = a.dataset or datasets.names()
    unknown = [n for n in names if n not in datasets.names() and not os.path.isfile(os.path.join(n, "set.json"))]
    if unknown:
        raise SystemExit(f"no dataset {', '.join(unknown)}: there are {', '.join(datasets.names())}")
    with open(a.table) as f:
        table = json.load(f)
    published = published_views(a.published)
    print(f"checked for the account {c.who()}" + ("" if a.uid else ": the one that runs this command. Sessions run under the account that starts the run (in a container: its --user)."))
    print(f"machine file: {C.MACHINE_FILE or 'none'}; DFB_DATA: {C.DATA}")
    seen = set()
    for name in names:
        info = datasets.info(name)
        dates = datasets.release_dates(name)
        print(f"\n===== dataset {name}, setting {a.setting}")
        if a.setting == "closed-book":
            print("  a closed-book session is given no data: nothing to check")
            continue
        for d in info["seqdb"]:
            check_seqdb(c, d["name"], C.seqdb(d["key"], d["name"]), d["key"], table.get(d["name"]), a.checksums)
        if a.setting == "open-book":
            root = os.path.dirname(datasets.pdb_view(name, dates[0]))
            print(f"\nPDB views   in a session: pdb/ = the view of its target's release date   here: {root}/<date>/   (setting {info.get('pdb_views', 'PDB_VIEWS')}; "
                  f"{len(dates)} dates, each with {', '.join(VIEW_FILES)} and mmCIF/<xx>/<id>.cif.gz)")
            why = c.enter(root) if os.path.isdir(root) else ""          # (passed through: a session is given one view, not the directory of them all)
            if why:                                                      # said once, not once per date
                c.add("UNREADABLE", root, why + ": chmod a+rx the data directories, a+x those above them")
                continue
            for date in dates:
                check_view(c, root, date, published, a.thorough, seen)
    print()
    counts = {s: sum(1 for r in c.rows if r[0] == s) for s in ("MISSING", "UNREADABLE", "DIFFERS", "LINK", "note")}
    if c.bad:
        print(f"NOT READY for {c.who()}: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n and s != "note") + ". docs/data.md says how each part is made.")
    elif a.setting == "closed-book":
        print("The closed-book setting needs no data.")
    else:
        print(f"All data of {', '.join(names)} ({a.setting}) are there and readable for {c.who()}"
              + (f"; {counts['note']} notes: differences from the published data that do not stop a run (docs/data.md, \"Fidelity\")." if counts["note"] else ", as published."))
    return 1 if c.bad else 0


if __name__ == "__main__":
    sys.exit(main())
