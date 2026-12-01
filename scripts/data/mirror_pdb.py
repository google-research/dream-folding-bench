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
"""A mirror of the Protein Data Bank's structure files (PDBx/mmCIF, gzip, as the archive distributes them), from which
the dated views are made (scripts/data/make_pdb_views.py; docs/data.md).

    scripts/data/mirror_pdb.py                       into <DFB_DATA>/pdb_archive/mmCIF of this machine's settings   (88 GB, 263,000 files)
    scripts/data/mirror_pdb.py --data DIR            into DIR/pdb_archive/mmCIF
    scripts/data/mirror_pdb.py --dry-run             print the rsync commands; fetch nothing
    scripts/data/mirror_pdb.py --only ab,cd          only these two-character directories

The archive keeps the file of entry 1abc at structures/divided/mmCIF/ab/1abc.cif.gz: 1,296 directories named by the
second and third character of the entry id. Each directory is copied with rsync, several at a time, from the three sites
of the wwPDB in turn (RCSB, PDBe, PDBj): a directory that one site fails to give is asked of the next, six times in all.
Files are copied unmodified, with the modification time the archive gives them, and readable by every user. Giving the
command again fetches only what has changed or is missing; files of entries that the archive has since withdrawn are
left where they are (a view takes its entries from the table of release dates, so they are in no view).

Needs rsync. Some hours with 8 directories at a time; the logs of rsync are kept beside the mirror (mirror_logs/).
"""
import argparse
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the same tree at the three sites; each entry: (options, source)
SITES = [(["--contimeout=30", "--port=33444"], "rsync.rcsb.org::ftp_data/structures/divided/mmCIF"),
         (["--contimeout=30"], "rsync.ebi.ac.uk::pub/databases/pdb/data/structures/divided/mmCIF"),
         (["--contimeout=30"], "rsync://rsync.pdbj.org/ftp_data/structures/divided/mmCIF")]
CHARS = "0123456789abcdefghijklmnopqrstuvwxyz"


def say(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def make_dirs(path):
    """Make a directory and the missing ones above it, each open to every user (755) whatever the umask here: a data
    directory that only its owner can enter hides everything below it from the account the sessions run under."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        make_dirs(os.path.dirname(path))
        os.mkdir(path)
        os.chmod(path, 0o755)


def command(site, xx, dest):
    """The rsync command that brings one directory up to date. --perms --chmod: files readable by every user whatever the
    umask here (sessions may run as another user). No --delete: nothing that is here is ever removed."""
    options, source = site
    return (["rsync", "-rlt", "--perms", "--chmod=D755,F644", "--timeout=120"] + options
            + [f"{source}/{xx}/", os.path.join(dest, xx) + "/"])


def one(xx, dest, sites, log, seconds):
    """Mirror one directory. -> (xx, state, number of files): state is "ok", "not at the sites" or "FAILED"."""
    start = sum(map(ord, xx))                                            # the first site asked differs from directory to directory: the load is spread
    make_dirs(os.path.join(dest, xx))
    absent = set()
    with open(os.path.join(log, xx + ".log"), "a") as f:
        for k in range(6):
            which = (start + k) % len(sites)
            cmd = command(sites[which], xx, dest)
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(map(shlex.quote, cmd)) + "\n")
            f.flush()
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=seconds)
            except subprocess.TimeoutExpired:
                f.write(f"(no end after {seconds} s)\n")
                continue
            f.write(r.stdout + r.stderr)
            if r.returncode == 0:
                return xx, "ok", len(os.listdir(os.path.join(dest, xx)))
            if r.returncode == 23 and "failed: No such file or directory" in r.stderr:      # the site has no directory of that name: the next site is asked at once
                absent.add(which)
                if len(absent) == len(sites):
                    break
                continue
            time.sleep(5 + 10 * k)
    if len(absent) == len(sites) and not os.listdir(os.path.join(dest, xx)):
        os.rmdir(os.path.join(dest, xx))
        return xx, "not at the sites", 0
    return xx, "FAILED", len(os.listdir(os.path.join(dest, xx)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="a data directory: the mirror is <data>/pdb_archive/mmCIF (default: DFB_DATA of this machine's settings)")
    ap.add_argument("--archive", default=None, help="the archive directory itself (the mirror is <archive>/mmCIF)")
    ap.add_argument("--jobs", type=int, default=8, help="directories at a time (default: %(default)s; be considerate of the public servers)")
    ap.add_argument("--only", default="", help="only these two-character directories, comma-separated")
    ap.add_argument("--seconds", type=int, default=7200, help="the longest one rsync call may take (default: %(default)s)")
    ap.add_argument("--source", default=None, help=argparse.SUPPRESS)          # another source (a local directory), for tests
    ap.add_argument("--dry-run", action="store_true", help="print the commands; fetch nothing")
    a = ap.parse_args(argv)
    if a.archive:
        archive = os.path.abspath(a.archive)
    elif a.data:
        archive = os.path.join(os.path.abspath(a.data), "pdb_archive")
    else:
        sys.path.insert(0, ROOT)
        from dfbench import config as C
        archive = os.path.join(C.DATA, "pdb_archive")
    dest, log = os.path.join(archive, "mmCIF"), os.path.join(archive, "mirror_logs")
    sites = [([], a.source.rstrip("/"))] if a.source else SITES
    dirs = [x for x in a.only.split(",") if x] or [p + q for p in CHARS for q in CHARS]
    bad = [x for x in dirs if len(x) != 2 or any(c not in CHARS for c in x)]
    if bad:
        raise SystemExit(f"--only: not two-character directory names: {', '.join(bad)}")
    if a.dry_run:
        say(f"would mirror {len(dirs)} directories into {dest}, {a.jobs} at a time; for each, the first of these that succeeds (six attempts):")
        for site in sites:
            print("  " + " ".join(map(shlex.quote, command(site, dirs[0], dest))))
        return 0
    make_dirs(dest)
    make_dirs(log)
    say(f"mirroring {len(dirs)} directories into {dest}, {a.jobs} at a time (what rsync says: {log}/<xx>.log)")
    counts = {"ok": 0, "not at the sites": 0, "FAILED": 0}
    files, failed = 0, []
    with ThreadPoolExecutor(a.jobs) as ex:
        for k, (xx, state, n) in enumerate(ex.map(lambda x: one(x, dest, sites, log, a.seconds), dirs)):
            counts[state] += 1
            files += n
            if state == "FAILED":
                failed.append(xx)
            if (k + 1) % 100 == 0 or k + 1 == len(dirs):
                say(f"  {k + 1} of {len(dirs)} directories, {files} files")
    say(f"{counts['ok']} directories up to date ({files} files), {counts['not at the sites']} not at the sites"
        + (f", {len(failed)} FAILED: {','.join(failed)} (give the command again; --only names them)" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
