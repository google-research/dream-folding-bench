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
"""Download and unpack the sequence databases of a dataset, in the exact versions of the published results (docs/data.md).

    scripts/data/get_seqdb.py --list                              what there is, with sizes
    scripts/data/get_seqdb.py --dataset casp16 --dry-run          what would be done and whether the disk holds all of it; nothing is fetched
    scripts/data/get_seqdb.py --dataset casp16                    UniRef30 2023_02, BFD, MGnify 2022_05      (2.3 TB; 2.75 TB with the archives)
    scripts/data/get_seqdb.py --dataset casp12                    uniprot20 2016_02, UniRef90 of UniProt 2016_04   (57 GB; 117 GB with the archives)
    scripts/data/get_seqdb.py mgnify uniprot20_2016_02            single databases, by name
    scripts/data/get_seqdb.py --dataset casp16 --check-remote     ask each server for the size of its file; nothing is fetched

The table of what each database is (address, size of the archive, every file with its size and SHA-256) is
scripts/data/seqdb.json; this program only carries it out, one database after the other:

    1. download the archive to <data>/downloads/ (curl; a broken download is taken up where it stopped; --parts N: in N
       pieces at a time, each kept under the bytes it holds, so that a call with another N starts those pieces anew)
    2. check the archive's size, and its SHA-256 where the table has one
    3. unpack into <data>/seqdb/<name>/ under the file names the table gives
    4. make every file readable by every user (chmod a+rX): the BFD archive unpacks with four files that only their
       owner can read, and a session that runs as another user then finds nothing and says nothing
    5. check the size of every file against the table (--checksums: also the SHA-256; hours for the BFD)

A database that is complete is left alone, so the command can be given again after an interruption. Archives are
kept (--delete-archives removes each one after its database has been checked). <data> is this machine's DFB_DATA
(--data DIR for another place); a database whose place this machine's settings name (SEQDB_...) goes there.

Needs curl, tar, gzip (pigz is used if it is there: several times faster), and for UniRef90 2016_04 also bash, grep, awk.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LONG = 14 * 24 * 3600                        # seconds: no step of this program is left to hang for ever (the BFD takes a day at most)

# UniRef90 of UniProt release 2016_04 as FASTA. The archive of that release holds no FASTA file, only XML (in
# uniref90.tar, as uniref90.xml.gz): this takes the representative sequence of every cluster out of it, as
#     >UniRef90_<id> <cluster name>
# with the sequence lines as they stand in the XML. One pass over the archive, nothing but the result is written; the
# two small text files of the release (README, uniref90.release_note) are taken from the same stream. The commands are
# the ones the file of the published results was made with; its SHA-256 is in seqdb.json.
UNIREF90_XML_TO_FASTA = r"""
set -euo pipefail
export LC_ALL=C
$UNZIP "$ARCHIVE" | tar xOf - uniref90.tar \
  | tee -p >(tar xf - -C "$OUT" README uniref90.release_note) \
  | tar xOf - uniref90.xml.gz | $UNZIP \
  | { grep -v -E '^<(p|d|m|r|/d|/m|/r|/e)' || true; } \
  | awk '/^<entry id="/ { split($0, a, "\""); id = a[2]; next }
         /^<name>/      { name = $0; sub(/^<name>Cluster: /, "", name); sub(/<\/name>.*/, "", name); next }
         /^<sequence /  { inseq = 1; print ">" id " " name; next }
         /^<\/sequence>/ { inseq = 0; next }
         inseq          { print }' > "$OUT/$FASTA.part"
wait                                                  # for the side branch that writes the two text files
[ -s "$OUT/README" ] && [ -s "$OUT/uniref90.release_note" ] && [ -s "$OUT/$FASTA.part" ]
mv "$OUT/$FASTA.part" "$OUT/$FASTA"
echo "sequences: $(grep -c '^>' "$OUT/$FASTA")" > "$OUT/COUNT"
"""


def say(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def gb(n):
    return f"{n / 1e9:,.1f} GB" if n is not None else "size not recorded"


def packed(db):
    """The size of a database's archive -> (bytes, as it is said). A download is held to `archive_bytes`; where the table
    has none, `archive_bytes_about` is a rough size for the reckoning of room alone."""
    exact, about = db.get("archive_bytes"), db.get("archive_bytes_about")
    return (exact, gb(exact)) if exact is not None else (about, "about " + gb(about)) if about else (0, gb(None))


def where(path):
    """-> (the directory that is there at or above `path`, the file system it lies on)."""
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return path, os.stat(path).st_dev


def table(path=None):
    with open(path or os.path.join(HERE, "seqdb.json")) as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def every_file(db):
    """{file name: [bytes, sha256]} of everything the database's directory holds: what a search reads and what else the archive brings."""
    return {**db["files"], **db.get("more", {})}


def problems(db, dest, checksums=False):
    """-> what is wrong with the database in `dest` (an empty list: complete)."""
    bad = []
    for name, (size, digest) in every_file(db).items():
        p = os.path.join(dest, name)
        if not os.path.isfile(p):
            bad.append(f"{name}: not there")
        elif size is not None and os.path.getsize(p) != size:
            bad.append(f"{name}: {os.path.getsize(p)} bytes, should be {size}")
        elif checksums and digest:
            say(f"  SHA-256 of {name} ({gb(size)}) ...")
            if sha256(p) != digest:
                bad.append(f"{name}: its SHA-256 is not {digest}")
    for name, target in db.get("links", {}).items():
        if not os.path.exists(os.path.join(dest, name)):
            bad.append(f"{name}: the link to {target} is not there")
    return bad


def curl(url, out, first=0, last=None, quiet=False):
    """Fetch url (or the bytes first..last of it) and append to `out`. No answer for ten minutes ends the attempt; curl
    itself tries again a few times. -> curl's exit code."""
    cmd = ["curl", "--fail", "--location", "--retry", "5", "--retry-delay", "20", "--connect-timeout", "60", "--speed-limit", "1000", "--speed-time", "600",
           "--user-agent", "curl", "--silent" if quiet else "--progress-bar", "--show-error"]
    if last is not None:
        cmd += ["--range", f"{first}-{last}"]
    elif first:
        cmd += ["--continue-at", str(first)]
    with open(out, "ab") as f:
        try:                                                                 # curl ends itself when nothing arrives for ten minutes (--speed-time)
            return subprocess.run(cmd + [url], stdout=f, timeout=LONG).returncode
        except subprocess.TimeoutExpired:
            return 28


def remote_size(url):
    """The size the server states for a file, without fetching it (None: it does not say). A length of 0 is no size: some
    servers answer the question so, without the file. (Taken for the size, it called the whole archive on the disk a cut
    one, to be removed, and a download ended before it began, with nothing to rename.)"""
    try:
        r = subprocess.run(["curl", "--silent", "--head", "--location", "--fail", "--max-time", "120", "--user-agent", "curl", url], capture_output=True, text=True, timeout=150)
    except subprocess.TimeoutExpired:
        return None
    sizes = [line.split(":", 1)[1].strip() for line in r.stdout.splitlines() if line.lower().startswith("content-length:")]
    return (int(sizes[-1]) or None) if r.returncode == 0 and sizes and sizes[-1].isdigit() else None


def archive_there(db, archive):
    """Is the archive on the disk, as far as its size tells? Where the table has no size, any file that is not empty: an
    empty one is what a download leaves that brought nothing."""
    size = os.path.getsize(archive) if os.path.isfile(archive) else 0
    return size > 0 and size == (db.get("archive_bytes") or size)


def pieces(part):
    """The files a download in pieces keeps beside the part file: <part>.<first byte>-<last byte>, one per piece (and
    <part>.<number>, as earlier versions of this program named them)."""
    d, name = os.path.split(part)
    return [os.path.join(d, n) for n in os.listdir(d) if n.startswith(name + ".") and re.fullmatch(r"\d+(-\d+)?", n[len(name) + 1:])]


def download(db, archive, parts=1):
    """The archive of a database, complete, at `archive`. A file already there with the right size is taken as it is."""
    size, urls = db.get("archive_bytes"), [db["url"]] + list(db.get("mirrors", []))
    if size is None and archive_there(db, archive):                          # no size to hold it to: the servers are asked, so that a cut file is not taken for the archive
        have, stated = os.path.getsize(archive), next((s for s in map(remote_size, urls) if s is not None), None)
        if stated not in (None, have):
            raise SystemExit(f"{archive} has {have} bytes and the server's file has {stated}: it is not the whole file. Remove it and give the command again to download it.")
        say(f"  the archive is there: {archive} (" + ("as large as the server's file" if stated else "its size is not recorded and no server states it: taken as it is") + ")")
        return
    if size is not None and archive_there(db, archive):
        say(f"  the archive is there: {archive}")
        return
    make_dirs(os.path.dirname(archive))
    part = archive + ".part"
    for url in urls:
        if size is None:                                                     # not recorded: what the server says, so that a download can be told complete
            size = remote_size(url)
        say(f"  downloading {url} ({gb(size)})" + (f" in {parts} pieces at a time" if parts > 1 and size else ""))
        code = None
        if parts > 1 and size:                                               # a server that is slow per connection: pieces side by side, then joined
            step = -(-size // parts)
            spans = [(i * step, min(size, (i + 1) * step) - 1) for i in range(parts) if i * step < size]
            # A piece is named by the bytes it holds. What an interrupted call with another number of pieces left lies at
            # other places of the file: joined as the beginnings of these pieces it gave an archive of the right size and
            # the wrong content, which no later call fetched again.
            mine = {f"{part}.{a}-{b}" for a, b in spans}
            for p in pieces(part):
                if p not in mine:
                    os.remove(p)

            def piece(span):
                a, b = span
                p = f"{part}.{a}-{b}"
                idle = 0
                while idle < 5:                                              # given up after five attempts in a row that brought nothing
                    have = os.path.getsize(p) if os.path.exists(p) else 0
                    if have >= b - a + 1:
                        return True
                    code = curl(url, p, a + have, b, quiet=True)
                    grew = (os.path.getsize(p) if os.path.exists(p) else 0) > have
                    if code == 22 and not grew:                              # the server refuses (not found, forbidden): asking again does not help
                        return False
                    idle = 0 if grew else idle + 1
                    if code != 0:
                        time.sleep(min(20, 2 ** idle))
                return False

            with ThreadPoolExecutor(parts) as ex:
                ok = all(ex.map(piece, spans))
            if ok:
                with open(part, "wb") as out:
                    for a, b in spans:
                        with open(f"{part}.{a}-{b}", "rb") as f:
                            shutil.copyfileobj(f, out, 1 << 24)
                for p in mine:
                    os.remove(p)
        else:
            idle = 0
            while idle < 5:                                                  # taken up where it stopped; given up after five attempts in a row that brought nothing
                have = os.path.getsize(part) if os.path.exists(part) else 0
                if size is not None and have >= size:
                    break
                code = curl(url, part, have)
                grew = (os.path.getsize(part) if os.path.exists(part) else 0) > have
                if code == 0 or (code == 22 and not grew):                   # done, or the server refuses (not found, forbidden): asking again does not help
                    break
                idle = 0 if grew else idle + 1
                time.sleep(min(20, 2 ** idle))
        # Whole: of the size that is known; where neither the table nor the server gives one, what curl itself called a
        # finished transfer and is not empty. (curl makes the part file before it asks: a server that refused or could not be
        # reached left an empty one, which was renamed to the archive and taken for it by every later call.)
        got = os.path.getsize(part) if os.path.exists(part) else 0
        if (got == size) if size is not None else (got > 0 and code == 0):
            os.rename(part, archive)
            for p in pieces(part):                                           # what an earlier call in pieces left: of no use any more
                os.remove(p)
            return
        say(f"  that did not give the whole file ({got} bytes)")
    raise SystemExit(f"could not download {db['url']}; the part that arrived is kept ({part}): give the command again to go on. "
                     f"A file fetched another way can be put at {archive}.")


def make_dirs(path):
    """Make a directory and the missing ones above it, each open to every user (755) whatever the umask here: a data
    directory that only its owner can enter hides everything below it from the account the sessions run under."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        make_dirs(os.path.dirname(path))
        os.mkdir(path)
        os.chmod(path, 0o755)


def unzip_command():
    return "pigz -dc" if shutil.which("pigz") else "gzip -dc"


def unpack(db, name, archive, dest):
    """Unpack the archive into `dest` under the names of the table, and make everything readable by every user."""
    work = dest + ".unpacking"
    shutil.rmtree(work, ignore_errors=True)
    make_dirs(work)
    how = db["how"]
    say(f"  unpacking ({how}) into {dest}")
    if how == "tar":                                                         # an archive of the files, with or without a directory around them
        tar = ["tar", "-x", "-f", archive, "-C", work, "--no-same-owner"] + (["--use-compress-program", "pigz"] if shutil.which("pigz") else ["-z"])
        subprocess.run(tar, check=True, timeout=LONG)
        wanted = set(every_file(db)) | set(db.get("links", {}))
        for dp, dn, fn in os.walk(work):
            for n in fn + [d for d in dn if os.path.islink(os.path.join(dp, d))]:
                if n in wanted and dp != work:
                    os.rename(os.path.join(dp, n), os.path.join(work, n))
        for dp, dn, fn in os.walk(work, topdown=False):                      # the directory the archive had around its files, now empty
            if dp != work and not os.listdir(dp):
                os.rmdir(dp)
    elif how == "gunzip":                                                    # one compressed file
        (target,) = db["files"]
        with open(os.path.join(work, target), "wb") as f:
            subprocess.run(unzip_command().split() + [archive], stdout=f, check=True, timeout=LONG)
    elif how == "uniref90-xml":
        (target,) = db["files"]
        env = dict(os.environ, ARCHIVE=archive, OUT=work, FASTA=target, UNZIP=unzip_command())
        subprocess.run(["bash", "-c", UNIREF90_XML_TO_FASTA], env=env, check=True, timeout=LONG)
    else:
        raise SystemExit(f"seqdb.json: {name}: no way of unpacking called {how!r}")
    for dp, dn, fn in os.walk(work):                                         # step 4 of the list at the top
        os.chmod(dp, 0o755)
        for n in fn:
            p = os.path.join(dp, n)
            if not os.path.islink(p):
                os.chmod(p, 0o755 if os.stat(p).st_mode & 0o100 else 0o644)
    make_dirs(dest)
    for n in os.listdir(work):
        os.replace(os.path.join(work, n), os.path.join(dest, n))
    os.rmdir(work)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="databases by name (see --list)")
    ap.add_argument("--dataset", action="append", default=[], help="every sequence database of this dataset (may be given more than once)")
    ap.add_argument("--list", action="store_true", help="the databases there are, with versions and sizes")
    ap.add_argument("--data", default=None, help="the data directory: databases go to <data>/seqdb/<name> (default: this machine's settings)")
    ap.add_argument("--downloads", default=None, help="where archives are kept (default: <data>/downloads)")
    ap.add_argument("--parts", type=int, default=1, help="download an archive in this many pieces at a time (the UniProt server is slow per connection: 16)")
    ap.add_argument("--checksums", action="store_true", help="also compare the SHA-256 of every unpacked file with the table (slow)")
    ap.add_argument("--delete-archives", action="store_true", help="remove an archive when its database has been unpacked and checked")
    ap.add_argument("--check-remote", action="store_true", help="only ask each server for the size of its file and compare with the table")
    ap.add_argument("--dry-run", action="store_true", help="say what would be done; fetch and write nothing")
    ap.add_argument("--table", default=None, help=argparse.SUPPRESS)           # another table of databases, for tests
    a = ap.parse_args(argv)

    dbs = table(a.table)
    if a.list:
        for name, db in dbs.items():
            print(f"{name:20s} {', '.join(db['datasets']):8s} archive {packed(db)[1]:>10s}, unpacked {gb(db['bytes']):>10s}  {db['about']}")
            print(f"{'':20s} {db['url']}")
        return 0
    sys.path.insert(0, ROOT)
    from dfbench import config as C
    from dfbench import datasets

    for ds in a.dataset:
        if ds not in datasets.names() and not os.path.isfile(os.path.join(ds, "set.json")):
            raise SystemExit(f"no dataset {ds!r}: there are {', '.join(datasets.names())}")
    keys = {}                                                                # database -> the setting that names its place on this machine
    for ds in datasets.names() + [x for x in a.dataset if x not in datasets.names()]:
        for d in datasets.info(ds)["seqdb"]:
            keys[d["name"]] = d["key"]
    names = list(a.names)
    for ds in a.dataset:
        names += [d["name"] for d in datasets.info(ds)["seqdb"] if d["name"] not in names]
    if not names:
        raise SystemExit("which databases? --dataset NAME, or names of --list (scripts/data/get_seqdb.py --help)")
    unknown = [n for n in names if n not in dbs]
    if unknown:
        raise SystemExit(f"not in scripts/data/seqdb.json: {', '.join(unknown)} (there are: {', '.join(dbs)})")
    data = os.path.abspath(a.data) if a.data else C.DATA
    downloads = os.path.abspath(a.downloads) if a.downloads else os.path.join(data, "downloads")

    def place(name):
        return os.path.join(data, "seqdb", name) if a.data else C.seqdb(keys.get(name, ""), name)

    if a.check_remote:
        bad = 0
        for name in names:
            for url in [dbs[name]["url"]] + list(dbs[name].get("mirrors", [])):
                there, want = remote_size(url), dbs[name].get("archive_bytes")
                state = "no answer, or no size stated" if there is None else "as recorded" if there == want else "size not recorded here" if want is None else f"DIFFERS from the recorded {want}"
                bad += there is None or (want is not None and there != want)
                print(f"{name:20s} {there if there is not None else '-':>14} bytes  {state}  {url}")
        return 1 if bad else 0

    def room(name, taken):
        """Has the disk room for this database once the databases before it, of this call, are there? `taken`: {file system:
        bytes} they take. Asked of the file system of the database and of the one of the archives.
        -> what is said about it (`text`), the answer (`fits`), what it takes itself and keeps (`keeps`), `download`, `unpacked`."""
        db, dest = dbs[name], place(name)
        archive = os.path.join(downloads, db["archive"])
        have = archive_there(db, archive)
        size, size_said = packed(db)
        (at, fs), (at_archive, fs_archive) = where(dest), where(downloads)
        need = {fs: db["bytes"]}
        need[fs_archive] = need.get(fs_archive, 0) + (0 if have else size)
        left = {x: shutil.disk_usage(p).free - taken.get(x, 0) for x, p in ((fs, at), (fs_archive, at_archive))}
        after = " after the databases before" if any(taken.get(x) for x in left) else ""
        text = [f"{name}: {db['about']}", f"  from {db['url']}",
                f"  archive {size_said} -> {archive}{' (there already)' if have else ''}; unpacked {gb(db['bytes'])} -> {dest}; free there{after}: {gb(left[fs])}"
                + (f"; for the archive: {gb(left[fs_archive])}" if fs_archive != fs else "")]
        short = [x for x in need if left[x] < need[x] * 1.02]
        for x in short:
            text.append(f"  NOT ENOUGH DISK{'' if len(left) == 1 else ' in ' + (at if x == fs else at_archive)}: about {gb(need[x])} are needed"
                        + ("" if a.dry_run else "; nothing is done for this database"))
        keeps = {fs: db["bytes"]}
        if not have and not a.delete_archives:
            keeps[fs_archive] = keeps.get(fs_archive, 0) + size
        return dict(text=text, fits=not short, keeps=keeps, download=0 if have else size, unpacked=db["bytes"])

    # The room is reckoned for all databases of the call before anything is fetched. Each one alone fits a disk that
    # cannot hold them all: the last one then stopped for want of room after days of downloading.
    failed, todo, taken, plan = [], [], {}, []
    for name in names:
        if os.path.isdir(place(name)) and not problems(dbs[name], place(name)):
            say(f"{name}: complete in {place(name)}, left alone")
            continue
        r = room(name, taken)
        plan.append(r)
        if a.dry_run or not r["fits"]:
            for line in r["text"]:
                say(line)
        if not r["fits"]:
            failed.append(name)
            continue
        for x, n in r["keeps"].items():
            taken[x] = taken.get(x, 0) + n
        todo.append(name)
        if a.dry_run:
            db = dbs[name]
            say(f"  would download, unpack ({db['how']}), make readable for every user, and check {len(every_file(db))} files against scripts/data/seqdb.json")
    if a.dry_run:
        fetch, unpacked = sum(r["download"] for r in plan), sum(r["unpacked"] for r in plan)
        if plan:
            kept = f"; {gb(fetch + unpacked)} while the archives are kept" if fetch and not a.delete_archives else ""
            say(f"together: {gb(fetch)} to download, {gb(unpacked)} unpacked{kept}")
        todo = []
    for name in todo:
        db, dest = dbs[name], place(name)
        archive = os.path.join(downloads, db["archive"])
        r = room(name, {})                                                   # (the databases before it are on the disk by now)
        for line in r["text"]:
            say(line)
        if not r["fits"]:
            failed.append(name)
            continue
        download(db, archive, a.parts)
        if db.get("archive_sha256"):
            say("  SHA-256 of the archive ...")
            if sha256(archive) != db["archive_sha256"]:
                raise SystemExit(f"{archive}: its SHA-256 is not {db['archive_sha256']}: not the file of the published results (remove it to download again)")
        try:
            unpack(db, name, archive, dest)
        except subprocess.CalledProcessError as ex:                          # tar, gzip or bash said why, above
            raise SystemExit(f"{name}: {archive} ({os.path.getsize(archive)} bytes) could not be unpacked: `{ex.cmd[0]}` ended with {ex.returncode}. "
                             + ("" if db.get("archive_bytes") else "Its size is not recorded in scripts/data/seqdb.json, so only this step tells a download that was cut. ")
                             + "If the archive is cut or damaged, remove it and give the command again: it is then downloaded again.")
        bad = problems(db, dest, a.checksums)
        if bad:
            say(f"  NOT COMPLETE: {'; '.join(bad)}")
            failed.append(name)
            continue
        say(f"  done: {len(every_file(db))} files, sizes as recorded" + (", SHA-256 as recorded" if a.checksums else "") + "; readable by every user")
        if a.delete_archives:
            os.remove(archive)
            say(f"  removed {archive}")
    if failed:
        say(f"NOT DONE: {', '.join(failed)}")
        return 1
    if not a.dry_run:
        say("all there. Check with the account that will run the sessions: scripts/data/check_data.py" + "".join(f" --dataset {d}" for d in a.dataset))
    return 0


if __name__ == "__main__":
    sys.exit(main())
