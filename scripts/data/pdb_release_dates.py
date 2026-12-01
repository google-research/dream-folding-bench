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
"""The day every entry of the Protein Data Bank was first released, and the sequences of all chains: the two tables the
dated views are cut by (scripts/data/make_pdb_views.py; docs/data.md).

    scripts/data/pdb_release_dates.py                    into <DFB_DATA>/pdb_archive of this machine's settings
    scripts/data/pdb_release_dates.py --data DIR         into DIR/pdb_archive
    scripts/data/pdb_release_dates.py --dry-run          say what would be fetched; fetch nothing

Writes into the archive directory (beside mmCIF/, which scripts/data/mirror_pdb.py makes):

    current_file_holdings.json.gz   the wwPDB's list of the entries the archive holds today          (17 MB)
    pdb_seqres.txt.gz               the wwPDB's file of the sequences of all chains                   (70 MB)
    release_dates.tsv               entry id <tab> first release <tab> deposition, one line per entry (7 MB)

The dates come from the RCSB data service: for every entry of the holdings list its `initial_release_date` (and
`deposit_date`), asked for 500 entries at a time. That is the day the entry first became public, which later
revisions of the entry do not change; it is the date a view is cut by. A table that is partly there is continued:
only entries not yet in it are asked for. Some minutes.

Entries withdrawn from the archive are not in the holdings list, so they are in no view, whenever they were released.
A table made later than the published one therefore differs a little from it (docs/data.md, "Fidelity").
"""
import argparse
import gzip
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOLDINGS = "https://files.wwpdb.org/pub/pdb/holdings/current_file_holdings.json.gz"
SEQRES = "https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz"
GRAPHQL = "https://data.rcsb.org/graphql"
QUERY = "query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id rcsb_accession_info{initial_release_date deposit_date}}}"
AGENT = {"User-Agent": "dream-folding-bench data scripts"}


def say(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def fetch_file(url, path, seconds=3600):
    """Download a file of some megabytes whole (to .part, then renamed)."""
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=120) as r, open(path + ".part", "wb") as f:
        end = time.time() + seconds
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            if time.time() > end:
                raise SystemExit(f"{url}: not complete after {seconds} s")
            f.write(b)
    os.replace(path + ".part", path)


def dates(ids, service=GRAPHQL):
    """-> [(entry, first release, deposition)] of up to some hundred entries. Tried six times, a little longer apart each time."""
    body = json.dumps({"query": QUERY, "variables": {"ids": ids}}).encode()
    for attempt in range(6):
        try:
            req = urllib.request.Request(service, data=body, headers=dict(AGENT, **{"Content-Type": "application/json"}))
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.load(r)
            out = []
            for e in (d.get("data") or {}).get("entries") or []:
                a = (e or {}).get("rcsb_accession_info") or {}
                if e and e.get("rcsb_id"):
                    out.append((e["rcsb_id"].lower(), (a.get("initial_release_date") or "")[:10], (a.get("deposit_date") or "")[:10]))
            return out
        except (urllib.error.URLError, OSError, ValueError) as ex:
            say(f"  the data service did not answer ({ex}); trying again")
            time.sleep(5 * (attempt + 1))
    return []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None, help="a data directory: the archive is <data>/pdb_archive (default: DFB_DATA of this machine's settings)")
    ap.add_argument("--archive", default=None, help="the archive directory itself")
    ap.add_argument("--batch", type=int, default=500, help="entries per question to the data service (default: %(default)s)")
    ap.add_argument("--jobs", type=int, default=8, help="questions at a time (default: %(default)s)")
    ap.add_argument("--refresh", action="store_true", help="fetch the holdings list and the sequence file again even if they are there")
    ap.add_argument("--service", default=GRAPHQL, help=argparse.SUPPRESS)       # another address, for tests
    ap.add_argument("--files", default=None, help=argparse.SUPPRESS)           # where the two files are fetched from, for tests
    ap.add_argument("--dry-run", action="store_true", help="say what would be done; fetch nothing")
    a = ap.parse_args(argv)
    if a.archive:
        archive = os.path.abspath(a.archive)
    elif a.data:
        archive = os.path.join(os.path.abspath(a.data), "pdb_archive")
    else:
        sys.path.insert(0, ROOT)
        from dfbench import config as C
        archive = os.path.join(C.DATA, "pdb_archive")
    hold, seqres, table = (os.path.join(archive, n) for n in ("current_file_holdings.json.gz", "pdb_seqres.txt.gz", "release_dates.tsv"))
    sources = {hold: HOLDINGS, seqres: SEQRES}
    if a.files:
        sources = {p: a.files.rstrip("/") + "/" + os.path.basename(p) for p in sources}
    if a.dry_run:
        for p, url in sources.items():
            say(f"would fetch {url} -> {p}" + (" (there already: kept, --refresh fetches it again)" if os.path.exists(p) and not a.refresh else ""))
        n = sum(1 for _ in open(table)) if os.path.exists(table) else 0
        say(f"would ask {a.service} for the release date of every entry of the holdings list not yet in {table} ({n} lines there), {a.batch} at a time")
        return 0
    os.makedirs(archive, exist_ok=True)
    os.chmod(archive, 0o755)
    for p, url in sources.items():
        if a.refresh or not os.path.exists(p):
            say(f"fetching {url}")
            fetch_file(url, p)
        say(f"{p}: {os.path.getsize(p):,} bytes")
    with gzip.open(hold, "rt") as f:
        ids = sorted(k.upper() for k in json.load(f))
    done = set()
    if os.path.exists(table):
        with open(table) as f:
            done = {line.split("\t")[0].upper() for line in f if line.strip()}
    todo = [i for i in ids if i not in done]
    say(f"{len(ids)} entries in the holdings list; {len(done)} in {table}; {len(todo)} to ask for")
    batches = [todo[i:i + a.batch] for i in range(0, len(todo), a.batch)]
    got = 0
    with open(table, "a") as f, ThreadPoolExecutor(a.jobs) as ex:
        for k, rows in enumerate(ex.map(lambda b: dates(b, a.service), batches)):
            for r in rows:
                f.write("\t".join(r) + "\n")
            f.flush()
            got += len(rows)
            if k % 50 == 0:
                say(f"  {k + 1} of {len(batches)} questions")
    lines = [line.rstrip("\n").split("\t") for line in open(table) if line.strip()]
    lines.sort()
    with open(table + ".part", "w") as f:                                     # in order of the entry id, each entry once
        seen = set()
        for r in lines:
            if r[0] not in seen:
                seen.add(r[0])
                f.write("\t".join(r) + "\n")
    shutil.move(table + ".part", table)
    without = sum(1 for r in lines if len(r) < 2 or not r[1])
    lacking = len(set(i.lower() for i in ids) - seen)
    say(f"{table}: {len(seen)} entries" + (f"; {without} without a release date (they are in no view)" if without else "")
        + (f"; {lacking} entries of the holdings list got NO ANSWER and are in no view: give the command again to ask for them once more" if lacking else ""))
    return 1 if lacking else 0


if __name__ == "__main__":
    sys.exit(main())
