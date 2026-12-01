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
"""The dated views of the Protein Data Bank: "the PDB as released before a date", one directory per release date of a
dataset's targets. A session of the open-book setting gets the view of its target's date as `pdb/` (docs/data.md).

    scripts/data/make_pdb_views.py --dataset casp16                 the views of every release date of the dataset
    scripts/data/make_pdb_views.py --dataset casp16 --dataset casp12 --dry-run     count, write nothing
    scripts/data/make_pdb_views.py --dates 2024-05-30 --views /tmp/check --no-links     the text files only, to compare with a view that exists
    scripts/data/make_pdb_views.py --dataset casp12 --from-view /data/pdb_views/2024-08-01     from a complete later view instead of the archive

Made from (ARCHIVE, by default <DFB_DATA>/pdb_archive; scripts/data/mirror_pdb.py and pdb_release_dates.py fill it):
    mmCIF/<xx>/<id>.cif.gz    a mirror of the wwPDB archive, the files as distributed
    release_dates.tsv         entry id <tab> day of its first release <tab> day of deposition
    pdb_seqres.txt.gz         the wwPDB's file of the sequences of all chains
and written to VIEWS (where this machine's settings say the views are: PDB_VIEWS, else <DFB_DATA>/pdb_views):
    <date>/mmCIF/<xx>/<id>.cif.gz    HARD LINKS to the mirror's files (copies where the mirror is on another file system)
    <date>/entries.tsv               entry id <tab> release date <tab> mmCIF/<xx>/<id>.cif.gz
    <date>/pdb_seqres.fasta          every protein chain of these entries:  >1abc_A released:YYYY-MM-DD length:N
    <date>/pdb_seqres_nr.fasta       identical sequences merged:  >1abc_A n:K chains:1abc_A,2xyz_B,...
    <date>/README.txt                the description the task text points the agent to

THE RULE, the same for every entry, with no knowledge of any target:
    an entry is in the view of date D  <=>  its release date is known, is EARLIER than D, and its file is in the mirror.
    a chain is listed  <=>  its entry is in the view, it is a protein (mol:protein), has at least 20 residues, and at
    least 80 % of them are one of the twenty standard amino acids.
So the structure of a target released on D is not in its own view, nor is anything released that day or later.

A view that exists is left alone; a view is built beside its place (<date>.making) and renamed when complete.
A mirror that is not complete gives no views: where more than a hundredth of the entries released before a date (and
more than 100) have no file, the command ends and names mirror_pdb.py (--incomplete makes the views all the same).
A view can give the views of every date up to its own (--from-view), not of a later one.
Time and space: reading the inputs takes under a minute and 2 GB of memory; the text files of a view of 2024 take
seconds and 330 MB; its 220,000 links take no further space on the mirror's file system (about 70 GB for each view
where they must be copies).
"""
import argparse
import bisect
import datetime
import errno
import gzip
import os
import re
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MINLEN = 20                                  # a chain shorter than this is not listed
STANDARD = set("ACDEFGHIKLMNPQRSTVWY")       # a chain is listed if at least 80 % of its residues are of these
# A mirror that is not complete: more than 100 of the entries released before a view's date, and more than one in a hundred
# of them, have a release date and no file. (A few always do: an entry withdrawn between the two downloads. scripts/data/
# check_data.py allows a view the same hundredth beside the published one, and reports a view that is further from it.)
FEW, SHARE = 100, 0.01

# The text every view carries, to the letter as in the views of the published results: the task text sends the agent
# to this file, so its wording is part of what a session is told.
README = """Protein Data Bank, as of the day before {D}
==========================================================
This directory is a copy of the public PDB archive restricted to the {n} entries released before {D}.

mmCIF/<xx>/<id>.cif.gz    the deposited structure files (PDBx/mmCIF, gzip), unmodified, in the archive's own layout:
                          <xx> = 2nd and 3rd character of the 4-character entry id (e.g. mmCIF/ab/1abc.cif.gz)
pdb_seqres.fasta          sequences (SEQRES) of all protein chains with at least 20 residues of these entries, one
                          record per chain: >1abc_A released:YYYY-MM-DD length:N      ({nch} chains)
pdb_seqres_nr.fasta       the same with identical sequences merged ({nu} distinct sequences):
                          >1abc_A n:K chains:1abc_A,2xyz_B,...   (K chains have this sequence; up to 30 are listed,
                          earliest release first; all of them are in pdb_seqres.fasta)
entries.tsv               entry id, release date, file path (one line per entry)
Chain ids are author chain ids (auth_asym_id). Everything here is read-only.
"""


def say(text):
    print(text, flush=True)


def make_dirs(path):
    """Make a directory and the missing ones above it, each open to every user (755) whatever the umask here: a data
    directory that only its owner can enter hides everything below it from the account the sessions run under."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        make_dirs(os.path.dirname(path))
        os.mkdir(path)
        os.chmod(path, 0o755)


# ------------------------------------------------------------------------------------------------ what a view is made from
def from_archive(archive, mmcif=None, release_dates=None, seqres=None):
    """-> (source directory of the files, {entry: release date} of the entries whose file is there, [(chain, date, sequence)]
    in the order of the wwPDB's file, {entry: release date} of the entries with a date but no file)."""
    mmcif = mmcif or os.path.join(archive, "mmCIF")
    release_dates = release_dates or os.path.join(archive, "release_dates.tsv")
    seqres = seqres or os.path.join(archive, "pdb_seqres.txt.gz")
    for p, how in ((mmcif, "scripts/data/mirror_pdb.py"), (release_dates, "scripts/data/pdb_release_dates.py"), (seqres, "scripts/data/pdb_release_dates.py")):
        if not os.path.exists(p):
            raise SystemExit(f"{p} is not there: {how} makes it (docs/data.md)")
    date = {}
    with open(release_dates) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")                            # by tabs: an entry without a release date has an empty field, and must not get its deposition date
            if len(p) >= 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p[1]):
                date[p[0].lower()] = p[1]
    there = set()
    for xx in os.listdir(mmcif):                                         # one listing per directory: faster than asking for 260,000 files one by one
        d = os.path.join(mmcif, xx)
        if len(xx) == 2 and os.path.isdir(d):
            there.update(n[:-7] for n in os.listdir(d) if n.endswith(".cif.gz"))
    missing = {e: d for e, d in sorted(date.items()) if e not in there}
    date = {e: d for e, d in date.items() if e in there}
    chains = []
    with gzip.open(seqres, "rt") as f:
        head = None
        for line in f:
            if line.startswith(">"):
                head = line[1:].split()
                continue
            if head is None or len(head) < 2 or head[1] != "mol:protein":
                continue
            s = line.strip().upper()
            entry, _, chain = head[0].partition("_")
            entry, head = entry.lower(), None
            if entry not in date or len(s) < MINLEN or sum(c in STANDARD for c in s) < 0.8 * len(s):
                continue
            chains.append((f"{entry}_{chain}", date[entry], s))
    return mmcif, date, chains, missing


def from_view(view):
    """The same from a complete view of a later date: it holds every earlier entry with its date, and the chains already chosen."""
    for n in ("entries.tsv", "pdb_seqres.fasta", "mmCIF"):
        if not os.path.exists(os.path.join(view, n)):
            raise SystemExit(f"{view} is not a view: it has no {n}")
    date = {}
    with open(os.path.join(view, "entries.tsv")) as f:
        for line in f:
            entry, released, _ = line.rstrip("\n").split("\t")
            date[entry] = released
    chains, head = [], None
    with open(os.path.join(view, "pdb_seqres.fasta")) as f:
        for line in f:
            if line.startswith(">"):
                head = re.match(r">(\S+) released:(\d{4}-\d{2}-\d{2}) ", line)
            elif head:
                chains.append((head.group(1), head.group(2), line.rstrip("\n")))
                head = None
    return os.path.join(view, "mmCIF"), date, chains, {}


def view_day(view, newest):
    """The date a view is of: as its README.txt says, else the name of its directory, else the day after its newest entry.
    The view of a day holds what was released BEFORE that day, so it can give the view of every day up to its own. Its
    newest entry is older than that (2024-07-31 in the view of 2024-08-01): measured by it, a view could not give itself."""
    try:
        with open(os.path.join(view, "README.txt")) as f:
            m = re.match(r"Protein Data Bank, as of the day before (\d{4}-\d{2}-\d{2})\s*$", f.readline())
    except OSError:
        m = None
    name = os.path.basename(os.path.abspath(view))
    if m:
        return m.group(1)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", name):
        return name
    return (datetime.date.fromisoformat(newest) + datetime.timedelta(days=1)).isoformat()


def not_complete(lack, entries):
    """Is a view that lacks the files of `lack` of its `entries` the view of a mirror that did not finish?"""
    return lack > max(FEW, SHARE * entries)


# ------------------------------------------------------------------------------------------------ one view
def select(day, date, chains):
    """What the view of `day` holds. -> (entries sorted, chains in order, [(sequence, its chains earliest first)] in order of first chain)."""
    keep = sorted(e for e, d in date.items() if d < day)
    mine = [(name, d, s) for name, d, s in chains if d < day]            # a chain's date is its entry's; `date` holds only entries whose file is there
    groups = {}
    for name, d, s in mine:
        groups.setdefault(s, []).append((d, name))
    return keep, mine, [(s, sorted(m)) for s, m in groups.items()]        # earliest release first; equal days by the chain's name


def build(day, source, date, chains, views, links=True):
    """Make <views>/<day>/. -> (entries, chains, distinct sequences), or None if it exists."""
    out = os.path.join(views, day)
    if os.path.exists(out):
        say(f"{day}: {out} exists, left alone")
        return None
    t0 = time.time()
    keep, mine, groups = select(day, date, chains)
    if not keep:
        raise SystemExit(f"{day}: no entry was released before that day in what the view is made from")
    assert max(date[e] for e in keep) < day
    tmp = out + ".making"
    shutil.rmtree(tmp, ignore_errors=True)                               # what an interrupted start left
    os.makedirs(tmp)
    with open(os.path.join(tmp, "entries.tsv"), "w") as f:
        for e in keep:
            f.write(f"{e}\t{date[e]}\tmmCIF/{e[1:3]}/{e}.cif.gz\n")
    copied = 0
    if links:
        made = set()
        for e in keep:
            sub = os.path.join(tmp, "mmCIF", e[1:3])
            if sub not in made:
                os.makedirs(sub, exist_ok=True)
                made.add(sub)
            src, dst = os.path.join(source, e[1:3], e + ".cif.gz"), os.path.join(sub, e + ".cif.gz")
            try:
                os.link(src, dst)
            except OSError as ex:                                        # the mirror is on another file system, or one that may not be linked to: a copy
                if ex.errno not in (errno.EXDEV, errno.EPERM, errno.EROFS, errno.EMLINK, errno.EACCES):
                    raise
                shutil.copyfile(src, dst)
                os.chmod(dst, 0o644)
                copied += 1
    with open(os.path.join(tmp, "pdb_seqres.fasta"), "w") as f:
        for name, d, s in mine:
            f.write(f">{name} released:{d} length:{len(s)}\n{s}\n")
    with open(os.path.join(tmp, "pdb_seqres_nr.fasta"), "w") as f:
        for s, members in groups:
            f.write(f">{members[0][1]} n:{len(members)} chains:{','.join(n for _, n in members[:30])}\n{s}\n")
    with open(os.path.join(tmp, "README.txt"), "w") as f:
        f.write(README.format(D=day, n=len(keep), nch=len(mine), nu=len(groups)))
    # Readable by every user, whatever the umask here: sessions may run as another user, and a file only its owner can
    # read makes searches fail without a word. (A linked file shares its mode with the mirror's: scripts/data/check_data.py looks.)
    for n in ("entries.tsv", "pdb_seqres.fasta", "pdb_seqres_nr.fasta", "README.txt"):
        os.chmod(os.path.join(tmp, n), 0o644)
    for dp, _, _ in os.walk(tmp):
        os.chmod(dp, 0o755)
    os.rename(tmp, out)
    say(f"{day}: {len(keep)} entries (newest {max(date[e] for e in keep)}), {len(mine)} chains, {len(groups)} distinct sequences"
        + (f"; {copied} files copied, not linked" if copied else "") + ("" if links else "; text files only") + f"; {time.time() - t0:.0f} s; {out}")
    return len(keep), len(mine), len(groups)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", action="append", default=[], help="make the views of this dataset's release dates (may be given more than once)")
    ap.add_argument("--dates", default="", help="these dates instead, or besides: YYYY-MM-DD, comma-separated")
    ap.add_argument("--data", default=None, help="a data directory: the archive is <data>/pdb_archive, the views go to <data>/pdb_views (default: this machine's settings)")
    ap.add_argument("--archive", default=None, help="the mirror with release_dates.tsv and pdb_seqres.txt.gz (default: <data>/pdb_archive)")
    ap.add_argument("--mmcif", default=None, help="the mirror's file tree, if not <archive>/mmCIF")
    ap.add_argument("--release-dates", default=None, help="the table of release dates, if not <archive>/release_dates.tsv")
    ap.add_argument("--seqres", default=None, help="the wwPDB's sequence file, if not <archive>/pdb_seqres.txt.gz")
    ap.add_argument("--from-view", default=None, metavar="DIR", help="make the views from this complete view of a later date instead of the archive")
    ap.add_argument("--views", default=None, help="where the views are made (default: <data>/pdb_views with --data, else where this machine's settings say a dataset's views are)")
    ap.add_argument("--incomplete", action="store_true", help="make the views although the mirror lacks the files of many entries that have a release date "
                    "(they are then not the views of the published results; scripts/data/check_data.py says so)")
    ap.add_argument("--no-links", action="store_true", help="the text files only, no structure files (to compare with a view that exists)")
    ap.add_argument("--dry-run", action="store_true", help="say what each view would hold; write nothing")
    a = ap.parse_args(argv)

    sys.path.insert(0, ROOT)
    from dfbench import config as C
    from dfbench import datasets

    views = os.path.abspath(a.views) if a.views else os.path.join(os.path.abspath(a.data), "pdb_views") if a.data else None
    todo = {}                                                            # date -> where its view goes
    for name in a.dataset:
        if name not in datasets.names() and not os.path.isdir(name):
            raise SystemExit(f"no dataset {name!r}: there are {', '.join(datasets.names())}")
        for d in datasets.release_dates(name):
            todo.setdefault(d, views or os.path.dirname(datasets.pdb_view(name, d)))
    for d in [x for x in a.dates.split(",") if x]:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            raise SystemExit(f"--dates: {d!r} is not a date YYYY-MM-DD")
        todo.setdefault(d, views or C.PDB_VIEWS)
    if not todo:
        raise SystemExit("nothing to do: give --dataset NAME (its release dates) or --dates (scripts/data/make_pdb_views.py --help)")

    t0 = time.time()
    wanted = sorted(d for d in todo if not os.path.exists(os.path.join(todo[d], d)))      # a view that is there is left alone, whatever the source could give
    last = None                                                          # the last day the source can give the view of (a mirror: any day)
    if a.from_view:
        source, date, chains, missing = from_view(a.from_view)
        if not date:
            raise SystemExit(f"the view {a.from_view} lists no entry in its entries.tsv")
        last = view_day(a.from_view, max(date.values()))
        say(f"from the view {a.from_view}: {len(date)} entries, {len(chains)} chains ({time.time() - t0:.0f} s)")
        late = [d for d in wanted if d > last]                           # a view of a later day would silently lack what was released in between
        if late:
            raise SystemExit(f"the view {a.from_view} holds what was released before {last}: it cannot give the views of {', '.join(late)}")
    else:
        archive = a.archive or os.path.join(os.path.abspath(a.data) if a.data else C.DATA, "pdb_archive")
        source, date, chains, missing = from_archive(archive, a.mmcif, a.release_dates, a.seqres)
        say(f"from the mirror {source}: {len(date)} entries with a release date and a file, {len(chains)} protein chains to list ({time.time() - t0:.0f} s)")
        if missing:
            say(f"NOTE: {len(missing)} entries have a release date but no file in the mirror and are in no view (run scripts/data/mirror_pdb.py again): "
                + ", ".join(list(missing)[:8]) + (" ..." if len(missing) > 8 else ""))
            # How much of each view that is: a mirror that did not finish gives views that hold a part of what the
            # sessions of the published results could search, and nothing but the NOTE above said so.
            days, gone = sorted(date.values()), sorted(missing.values())
            lack = {d: (bisect.bisect_left(gone, d), bisect.bisect_left(gone, d) + bisect.bisect_left(days, d)) for d in wanted}
            short = [d for d in wanted if not_complete(*lack[d])]
            if short and not a.incomplete:
                which = f"view of {short[0]}" if len(short) == 1 else f"views of {short[0]} to {short[-1]}"
                raise SystemExit(f"the mirror is not complete: of the {lack[short[-1]][1]} entries released before {short[-1]}, {lack[short[-1]][0]} have no file in it. "
                                 f"The {which} would lack them and would not be what the published results had. Run scripts/data/mirror_pdb.py again "
                                 "until no directory FAILED (it fetches only what is missing); --incomplete makes the views from what is there.")
    made = 0
    for d in sorted(todo):
        if a.dry_run:
            if last and d > last:                                        # (it is there: else the command had ended above)
                say(f"{d}: {os.path.join(todo[d], d)} exists, would be left alone (a later day than the source view: not counted)")
                continue
            keep, mine, groups = select(d, date, chains)
            state = "exists, would be left alone" if os.path.exists(os.path.join(todo[d], d)) else "would be made"
            say(f"{d}: {len(keep)} entries, {len(mine)} chains, {len(groups)} distinct sequences; {os.path.join(todo[d], d)} {state}")
        else:
            make_dirs(todo[d])
            made += build(d, source, date, chains, todo[d], links=not a.no_links) is not None
    if not a.dry_run:
        say(f"{made} views made, {len(todo) - made} were there ({time.time() - t0:.0f} s). Check them: scripts/data/check_data.py --dataset NAME")
    return 0


if __name__ == "__main__":
    sys.exit(main())
