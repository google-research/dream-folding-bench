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
"""The scripts that prepare the data, on made-up data: no download, no data of this machine, nothing outside the test directory.

    python scripts/data/test_data_scripts.py [WORD ...]        or        python -m pytest scripts/data/test_data_scripts.py

A made-up archive of seven entries stands for the Protein Data Bank, a web server on this machine for the servers the
databases come from, a local directory for the rsync sites. What is checked:
  views        the rule of a dated view to the letter (released BEFORE the date, file in the mirror, which chains are listed),
               hard links, copies where links are refused, modes, a second call, views made from a view (every date up to
               its own, none later), a mirror that is not complete
  check_data   every state it can report: missing, unreadable (file and directory, for this user and for another), another
               size, a link out of the directory, a view that holds an entry of its own date, a view too far from the
               published one of its date, a file in a view that its list does not name
  get_seqdb    download (whole, taken up again, in pieces, with pieces of another number left behind, one that brings
               nothing, a server that states no size or a size of 0), the three ways of unpacking, modes, the check against
               the table, the room for all databases together
  the tables   seqdb.json and pdb_views_published.tsv agree with the datasets
Needs curl, tar, gzip, rsync, bash, grep, awk (a test whose tool is not here is skipped). The test of another account's
view of the data is skipped where no other account could reach the tests' directory.
"""
import gzip
import hashlib
import http.server
import importlib.util
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "tests"))
sys.path.insert(0, REPO)
import support as T  # noqa: E402

S1, S2, S3, S4 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKL", "MKVLAAGIVGLLLAQWEENRKKYDDPSTFH", "GSHMASMTGGQQMGRGSEFELRRQACGRTR", "WWWWWYYYYYFFFFFHHHHHKKKKKRRRRR"
ENTRIES = {  # entry: (first release, has a file in the mirror)
    "1aaa": ("2016-01-06", True), "2bbb": ("2016-05-04", True), "3ccc": ("2024-05-01", True), "4ddd": ("2016-02-03", False),
    "5eee": (None, True), "6fff": ("2015-03-04", True), "7ggg": ("", True)}
SEQRES = [("1aaa_A", "mol:protein", S1), ("1aaa_B", "mol:protein", S2), ("2bbb_A", "mol:protein", S2), ("2bbb_B", "mol:na", "ACGTACGTACGTACGTACGTACGTA"),
          ("3ccc_A", "mol:protein", S1), ("3ccc_a", "mol:protein", "ACDEFGHIKLMNPQRSTVW"), ("4ddd_A", "mol:protein", S3), ("5eee_A", "mol:protein", S4),
          ("6fff_A", "mol:protein", "XXXXXXAAAAAAAAAAAAAAAAAAA"), ("6fff_B", "mol:protein", "acdefghiklmnpqrstvwy"), ("7ggg_A", "mol:protein", S3)]
DATES = ["2016-05-04", "2016-05-05", "2024-05-02"]


def need(*tools):
    lacking = [t for t in tools if not shutil.which(t)]
    if lacking:
        T.skip("not on this machine: " + ", ".join(lacking))


def script(name, *args, env=None, cwd=None):
    """Run one of the scripts as a program. -> (exit code, everything it printed)."""
    r = subprocess.run([sys.executable, os.path.join(HERE, name), *map(str, args)], capture_output=True, text=True, timeout=300, env=env, cwd=cwd)
    return r.returncode, r.stdout + r.stderr


def world(d, seqdb=()):
    """A data directory with the made-up archive, a made-up dataset, and settings that see nothing of this machine.
    -> (environment for the scripts, data directory, dataset directory)."""
    data, ds = os.path.join(d, "data"), os.path.join(d, "tiny")
    arch = os.path.join(data, "pdb_archive")
    for e, (_, there) in ENTRIES.items():
        if there:
            os.makedirs(os.path.join(arch, "mmCIF", e[1:3]), exist_ok=True)
            with gzip.open(os.path.join(arch, "mmCIF", e[1:3], e + ".cif.gz"), "wt") as f:
                f.write(f"data_{e.upper()}\n#\n_entry.id {e.upper()}\n")
    with open(os.path.join(arch, "release_dates.tsv"), "w") as f:
        for e, (day, _) in ENTRIES.items():
            if day is not None:
                f.write(f"{e}\t{day}\t2000-01-01\n")
    with gzip.open(os.path.join(arch, "pdb_seqres.txt.gz"), "wt") as f:
        for name, mol, seq in SEQRES:
            f.write(f">{name} {mol} length:{len(seq)}  SOME PROTEIN\n{seq}\n")
    os.makedirs(ds)
    with open(os.path.join(ds, "set.json"), "w") as f:
        json.dump(dict(format=1, name="tiny", targets=[dict(target=f"X{k}", sequence="ACDE", length=4, release_date=day, numbering=[1, 2, 3, 4], units=[])
                                                        for k, day in enumerate(DATES)]), f)
    with open(os.path.join(ds, "dataset.json"), "w") as f:
        json.dump(dict(name="tiny", pdb_views="PDB_VIEWS", seqdb=[dict(name=n, key="SEQDB_" + n.upper(), about=n) for n in seqdb]), f)
    with open(os.path.join(d, "machine.json"), "w") as f:
        f.write("{}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SEQDB_", "PDB_VIEWS", "DFB_"))}
    env.update(DFB_MACHINE=os.path.join(d, "machine.json"), DFB_DATA=data)
    return env, data, ds


def read(path):
    with open(path) as f:
        return f.read()


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def published(d, rows=None):
    """A table of published views for the made-up archive, as scripts/data/pdb_views_published.tsv is for the real one:
    by default the views of the first two days with what the made-up archive gives them, none of the third. -> its path.
    rows: {day: (entries, chains, distinct sequences)} instead; the checksum of the list is the made-up archive's."""
    counts = rows or {DATES[0]: (2, 3, 3), DATES[1]: (3, 4, 3)}
    path = os.path.join(d, "published.tsv")
    with open(path, "w") as f:
        f.write("date\tdatasets\tentries\tchains\tdistinct_sequences\tnewest_entry\tsha256_of_entries_tsv\n")
        for day, (entries, chains, distinct) in sorted(counts.items()):
            mine = sorted(e for e, (released, there) in ENTRIES.items() if there and released and released < day)
            listed = "".join(f"{e}\t{ENTRIES[e][0]}\tmmCIF/{e[1:3]}/{e}.cif.gz\n" for e in mine)
            f.write(f"{day}\ttiny\t{entries}\t{chains}\t{distinct}\t{max(ENTRIES[e][0] for e in mine)}\t{hashlib.sha256(listed.encode()).hexdigest()}\n")
    return path


def another_account(d):
    """-> the number of an account that neither owns what the tests write nor is in its group, as check_data.py
    --uid takes it. What the test made under `d` is first given the modes a usual umask gives; the tests' own
    directory above it is one others can enter where the tests made it themselves (tests/support.py: tempfile makes it
    for its owner alone). A directory further up that keeps others out is not the tests' to change (a DFB_TEST_DIR as it
    was given, a temporary directory under a home directory of mode 750): there the test is skipped, since check_data.py
    then names that directory, rightly, and never comes to the file the test is about."""
    d = os.path.realpath(d)
    for dp, dn, fn in os.walk(d):
        os.chmod(dp, 0o755)
        for n in fn:
            if not os.path.islink(os.path.join(dp, n)):
                os.chmod(os.path.join(dp, n), 0o644)
    p = d
    while True:
        if not os.stat(p).st_mode & 0o001:
            T.skip(f"others cannot pass through {p} ({stat.filemode(os.stat(p).st_mode)}): check_data.py cannot be asked about another account's view of the tests' files")
        if p == os.path.dirname(p):
            return 65534 if os.getuid() != 65534 else 65533
        p = os.path.dirname(p)


# ------------------------------------------------------------------------------------------------ the dated views
def test_a_view_holds_exactly_what_was_released_before_its_date():
    env, data, ds = world(T.scratch("views"))
    old = os.umask(0o077)                                                # a user whose files are private by default: the view must be readable all the same
    try:
        code, out = script("make_pdb_views.py", "--dataset", ds, env=env)
    finally:
        os.umask(old)
    assert code == 0, out
    views, mirror = os.path.join(data, "pdb_views"), os.path.join(data, "pdb_archive", "mmCIF")
    assert sorted(os.listdir(views)) == DATES, out
    assert "1 entries have a release date but no file in the mirror" in out and "4ddd" in out, out
    v = os.path.join(views, "2016-05-04")
    # 2bbb was released ON that day: not in the view. 4ddd has no file, 5eee and 7ggg no date: in no view.
    assert read(v + "/entries.tsv") == "1aaa\t2016-01-06\tmmCIF/aa/1aaa.cif.gz\n6fff\t2015-03-04\tmmCIF/ff/6fff.cif.gz\n"
    assert sorted(os.listdir(v + "/mmCIF")) == ["aa", "ff"] and os.listdir(v + "/mmCIF/aa") == ["1aaa.cif.gz"]
    # proteins of 20 residues or more with at least 80 % standard residues, in the order of the sequence file, upper case
    assert read(v + "/pdb_seqres.fasta") == (f">1aaa_A released:2016-01-06 length:30\n{S1}\n>1aaa_B released:2016-01-06 length:30\n{S2}\n"
                                              ">6fff_B released:2015-03-04 length:20\nACDEFGHIKLMNPQRSTVWY\n")
    assert read(v + "/pdb_seqres_nr.fasta") == f">1aaa_A n:1 chains:1aaa_A\n{S1}\n>1aaa_B n:1 chains:1aaa_B\n{S2}\n>6fff_B n:1 chains:6fff_B\nACDEFGHIKLMNPQRSTVWY\n"
    text = read(v + "/README.txt")
    assert text.startswith("Protein Data Bank, as of the day before 2016-05-04\n") and "restricted to the 2 entries released before 2016-05-04." in text
    assert "(3 chains)" in text and "(3 distinct sequences)" in text
    # the next day's view has it; identical sequences are merged under the chain released first
    v2 = os.path.join(views, "2016-05-05")
    assert [x.split("\t")[0] for x in read(v2 + "/entries.tsv").splitlines()] == ["1aaa", "2bbb", "6fff"]
    assert f">1aaa_B n:2 chains:1aaa_B,2bbb_A\n{S2}\n" in read(v2 + "/pdb_seqres_nr.fasta") and "2bbb_B" not in read(v2 + "/pdb_seqres.fasta")
    v3 = os.path.join(views, "2024-05-02")
    assert [x.split("\t")[0] for x in read(v3 + "/entries.tsv").splitlines()] == ["1aaa", "2bbb", "3ccc", "6fff"]
    assert f">1aaa_A n:2 chains:1aaa_A,3ccc_A\n{S1}\n" in read(v3 + "/pdb_seqres_nr.fasta") and "3ccc_a" not in read(v3 + "/pdb_seqres.fasta")
    # the structure files are the mirror's own files (hard links), unmodified; everything can be read by every user
    a, b = os.stat(v + "/mmCIF/aa/1aaa.cif.gz"), os.stat(mirror + "/aa/1aaa.cif.gz")
    assert (a.st_ino, a.st_dev) == (b.st_ino, b.st_dev) and a.st_nlink == 4, a
    for n in ("entries.tsv", "pdb_seqres.fasta", "pdb_seqres_nr.fasta", "README.txt"):
        assert mode(os.path.join(v, n)) == 0o644, n
    assert mode(v) == 0o755 and mode(v + "/mmCIF") == 0o755 and mode(v + "/mmCIF/aa") == 0o755 and mode(views) == 0o755
    assert not [n for n in os.listdir(views) if n.endswith(".making")]


def test_a_view_that_exists_is_left_alone_and_a_dry_run_writes_nothing():
    env, data, ds = world(T.scratch("views_again"))
    code, out = script("make_pdb_views.py", "--dataset", ds, "--dry-run", env=env)
    assert code == 0 and not os.path.exists(os.path.join(data, "pdb_views")), out
    assert "2016-05-04: 2 entries, 3 chains, 3 distinct sequences" in out and "would be made" in out, out
    assert script("make_pdb_views.py", "--dataset", ds, env=env)[0] == 0
    v = os.path.join(data, "pdb_views", "2016-05-04")
    with open(v + "/README.txt", "a") as f:
        f.write("a mark\n")
    code, out = script("make_pdb_views.py", "--dataset", ds, env=env)
    assert code == 0 and "exists, left alone" in out and "0 views made, 3 were there" in out, out
    assert read(v + "/README.txt").endswith("a mark\n")
    # what an interrupted start left is not taken for a view, and does not stop the next start
    shutil.rmtree(os.path.join(data, "pdb_views", "2016-05-05"))
    os.makedirs(os.path.join(data, "pdb_views", "2016-05-05.making", "mmCIF"))
    code, out = script("make_pdb_views.py", "--dataset", ds, env=env)
    assert code == 0 and "1 views made, 2 were there" in out and os.path.isfile(os.path.join(data, "pdb_views", "2016-05-05", "README.txt")), out


def test_views_from_a_later_view_are_the_same_and_text_only_views_have_no_files():
    env, data, ds = world(T.scratch("views_from_view"))
    assert script("make_pdb_views.py", "--dataset", ds, env=env)[0] == 0
    views, other = os.path.join(data, "pdb_views"), os.path.join(data, "other")
    code, out = script("make_pdb_views.py", "--dates", "2016-05-04,2016-05-05", "--from-view", os.path.join(views, "2024-05-02"), "--views", other, env=env)
    assert code == 0, out
    for day in ("2016-05-04", "2016-05-05"):
        for n in ("entries.tsv", "pdb_seqres.fasta", "pdb_seqres_nr.fasta", "README.txt"):
            assert read(os.path.join(other, day, n)) == read(os.path.join(views, day, n)), (day, n)
        assert sorted(os.listdir(os.path.join(other, day, "mmCIF"))) == sorted(os.listdir(os.path.join(views, day, "mmCIF")))
    assert os.stat(other + "/2016-05-04/mmCIF/aa/1aaa.cif.gz").st_ino == os.stat(views + "/2016-05-04/mmCIF/aa/1aaa.cif.gz").st_ino
    # a view cannot give a view of a later day than its own
    code, out = script("make_pdb_views.py", "--dates", "2030-01-01", "--from-view", os.path.join(views, "2016-05-04"), "--views", other, env=env)
    assert code != 0 and "cannot give the views of 2030-01-01" in out, out
    code, out = script("make_pdb_views.py", "--dates", "2016-05-05", "--views", os.path.join(data, "text"), "--no-links", env=env)
    assert code == 0 and not os.path.exists(os.path.join(data, "text", "2016-05-05", "mmCIF")), out
    assert read(os.path.join(data, "text", "2016-05-05", "pdb_seqres.fasta")) == read(os.path.join(views, "2016-05-05", "pdb_seqres.fasta"))
    code, out = script("make_pdb_views.py", "--dates", "2016-5-5", env=env)
    assert code != 0 and "not a date" in out, out
    code, out = script("make_pdb_views.py", "--dataset", ds, "--archive", os.path.join(data, "nowhere"), env=env)
    assert code != 0 and "mirror_pdb.py" in out, out


def test_where_links_are_refused_the_files_are_copied_and_readable():
    d = T.scratch("views_copy")
    env, data, ds = world(d)
    spec = importlib.util.spec_from_file_location("make_pdb_views", os.path.join(HERE, "make_pdb_views.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    source, date, chains, missing = m.from_archive(os.path.join(data, "pdb_archive"))
    assert missing == {"4ddd": "2016-02-03"} and set(date) == {"1aaa", "2bbb", "3ccc", "6fff"}
    real, old = os.link, os.umask(0o077)

    def refuse(a, b):
        raise OSError(18, "Invalid cross-device link")                    # EXDEV: the mirror is on another file system

    os.link = refuse
    try:
        got = m.build("2016-05-05", source, date, chains, os.path.join(d, "views"))
    finally:
        os.link = real
        os.umask(old)
    assert got == (3, 4, 3), got
    f = os.path.join(d, "views", "2016-05-05", "mmCIF", "bb", "2bbb.cif.gz")
    assert os.stat(f).st_nlink == 1 and mode(f) == 0o644 and gzip.open(f, "rt").read().startswith("data_2BBB")


def test_a_view_gives_the_views_of_every_date_up_to_its_own():
    d = T.scratch("views_from_latest")
    env, data, ds = world(d)
    assert script("make_pdb_views.py", "--dataset", ds, env=env)[0] == 0
    views, other = os.path.join(data, "pdb_views"), os.path.join(data, "other")
    latest = os.path.join(views, DATES[-1])                              # its newest entry was released the day before its date, as in every view of a release day
    # The way of a machine that was given no mirror: the latest view, and from it every view of the dataset. Its own date is
    # among them: measured by its newest entry the view could not give itself, and the command ended before it made any.
    code, out = script("make_pdb_views.py", "--dataset", ds, "--from-view", latest, "--views", other, env=env)
    assert code == 0 and "3 views made, 0 were there" in out, out
    for day in DATES:
        for n in ("entries.tsv", "pdb_seqres.fasta", "pdb_seqres_nr.fasta", "README.txt"):
            assert read(os.path.join(other, day, n)) == read(os.path.join(views, day, n)), (day, n)
        assert sorted(os.listdir(os.path.join(other, day, "mmCIF"))) == sorted(os.listdir(os.path.join(views, day, "mmCIF")))
    # the same in the directory the view lies in: it is left alone, the others are made beside it
    alone = os.path.join(data, "alone")
    shutil.copytree(latest, os.path.join(alone, DATES[-1]))
    code, out = script("make_pdb_views.py", "--dataset", ds, "--from-view", os.path.join(alone, DATES[-1]), "--views", alone, env=env)
    assert code == 0 and "2 views made, 1 were there" in out and sorted(os.listdir(alone)) == DATES, out
    assert read(os.path.join(alone, DATES[0], "entries.tsv")) == read(os.path.join(views, DATES[0], "entries.tsv"))
    # a day between a view's newest entry (2016-05-04 here) and its own date is given; the day after its date is not
    assert script("make_pdb_views.py", "--dates", "2020-01-01,2018-06-01", "--views", os.path.join(data, "wide"), env=env)[0] == 0
    wide = os.path.join(data, "wide", "2020-01-01")
    code, out = script("make_pdb_views.py", "--dates", "2018-06-01,2020-01-01", "--from-view", wide, "--views", os.path.join(data, "wide2"), env=env)
    assert code == 0 and "2 views made" in out, out
    for n in ("entries.tsv", "pdb_seqres.fasta", "pdb_seqres_nr.fasta", "README.txt"):
        assert read(os.path.join(data, "wide2", "2018-06-01", n)) == read(os.path.join(data, "wide", "2018-06-01", n)), n
    code, out = script("make_pdb_views.py", "--dates", "2018-06-01,2020-01-02", "--from-view", wide, "--views", os.path.join(data, "wide3"), env=env)
    assert code != 0 and "holds what was released before 2020-01-01: it cannot give the views of 2020-01-02" in out and not os.path.exists(os.path.join(data, "wide3")), out
    # a later view that is there is left alone, and does not stop the earlier ones; a dry run does not count what the source cannot know
    shutil.rmtree(os.path.join(views, DATES[0]))
    base = ("make_pdb_views.py", "--dataset", ds, "--from-view", os.path.join(views, DATES[1]))
    code, out = script(*base, "--dry-run", env=env)
    assert code == 0 and f"{DATES[0]}: 2 entries, 3 chains, 3 distinct sequences" in out and "would be made" in out, out
    assert re.search(DATES[2] + r": \S+ exists, would be left alone \(a later day than the source view: not counted\)", out) and not os.path.exists(os.path.join(views, DATES[0])), out
    code, out = script(*base, env=env)
    assert code == 0 and "1 views made, 2 were there" in out and os.path.isfile(os.path.join(views, DATES[0], "README.txt")), out
    # the date of a view: what its README says (a view copied under another name keeps its date), else the name of its directory,
    # else the day after its newest entry
    spec = importlib.util.spec_from_file_location("make_pdb_views", os.path.join(HERE, "make_pdb_views.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.view_day(latest, "2024-05-01") == DATES[-1]
    shutil.copytree(latest, os.path.join(d, "2031-01-01"))
    assert m.view_day(os.path.join(d, "2031-01-01"), "2024-05-01") == DATES[-1]
    os.remove(os.path.join(d, "2031-01-01", "README.txt"))
    assert m.view_day(os.path.join(d, "2031-01-01"), "2024-05-01") == "2031-01-01"
    os.rename(os.path.join(d, "2031-01-01"), os.path.join(d, "a_view"))
    assert m.view_day(os.path.join(d, "a_view"), "2024-05-01") == "2024-05-02" and m.view_day(os.path.join(d, "a_view"), "2023-12-31") == "2024-01-01"


def test_a_mirror_that_is_not_complete_gives_no_views():
    env, data, ds = world(T.scratch("views_incomplete"))
    arch, views = os.path.join(data, "pdb_archive"), os.path.join(data, "pdb_views")

    def without_a_file(first, n):                                        # entries with a release date and no file: what directories that FAILED leave of a mirror
        with open(os.path.join(arch, "release_dates.tsv"), "a") as f:
            f.write("".join(f"9{k:03d}\t2015-06-01\t2000-01-01\n" for k in range(first, first + n)))

    # a hundred of them (with the one of the made-up archive) are still the few that an archive in motion leaves: a NOTE, the views are made
    without_a_file(0, 99)
    code, out = script("make_pdb_views.py", "--dataset", ds, env=env)
    assert code == 0 and "NOTE: 100 entries have a release date but no file in the mirror" in out and "3 views made" in out, out
    shutil.rmtree(views)
    # one more, and nearly everything released before each date is missing: no view is made, and the command does not end well
    without_a_file(99, 1)
    for more in ((), ("--dry-run",)):
        code, out = script("make_pdb_views.py", "--dataset", ds, *more, env=env)
        assert code != 0 and "the mirror is not complete: of the 105 entries released before 2024-05-02, 101 have no file in it" in out, out
        assert "The views of 2016-05-04 to 2024-05-02 would lack them" in out and "mirror_pdb.py" in out and "--incomplete" in out and not os.path.exists(views), out
    # said so, the views are made from what is there ...
    code, out = script("make_pdb_views.py", "--dataset", ds, "--incomplete", env=env)
    assert code == 0 and "3 views made" in out and sorted(os.listdir(views)) == DATES, out
    assert read(views + "/2016-05-04/entries.tsv") == "1aaa\t2016-01-06\tmmCIF/aa/1aaa.cif.gz\n6fff\t2015-03-04\tmmCIF/ff/6fff.cif.gz\n"
    # ... and views that are there are left alone, whatever the mirror lacks now
    code, out = script("make_pdb_views.py", "--dataset", ds, env=env)
    assert code == 0 and "0 views made, 3 were there" in out, out
    # the line: more than a hundred entries, and more than a hundredth of the view
    spec = importlib.util.spec_from_file_location("make_pdb_views", os.path.join(HERE, "make_pdb_views.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert [m.not_complete(*x) for x in ((100, 102), (101, 105), (1178, 117875), (1179, 117875), (2230, 223038), (2231, 223038), (150, 223038))] == [False, True, False, True, False, True, False]


# ------------------------------------------------------------------------------------------------ the check of the data
def tiny_database(data, name="tinydb"):
    """A made-up sequence database in its place, and the table that describes it."""
    place = os.path.join(data, "seqdb", name)
    os.makedirs(place)
    files = {}
    for n, text in ((f"{name}_a3m.ffdata", "a" * 300000), (f"{name}_a3m.ffindex", "b" * 100), ("md5sums", "c" * 10)):
        with open(os.path.join(place, n), "w") as f:
            f.write(text)
        files[n] = [len(text), hashlib.sha256(text.encode()).hexdigest()]
    table = os.path.join(data, "table.json")
    with open(table, "w") as f:
        json.dump({name: dict(about="a made-up database", datasets=["tiny"], url="http://127.0.0.1:9/none", archive="none.tar.gz", archive_bytes=1, how="tar",
                              bytes=sum(v[0] for v in files.values()), files={k: v for k, v in files.items() if k != "md5sums"}, more={"md5sums": files["md5sums"]})}, f)
    return place, table


def test_check_data_says_what_is_there_missing_unreadable_or_different():
    d = T.scratch("check")
    env, data, ds = world(d, seqdb=["tinydb"])
    place, table = tiny_database(data)
    assert script("make_pdb_views.py", "--dataset", ds, env=env)[0] == 0
    base = ("check_data.py", "--dataset", ds, "--table", table, "--published", published(d))
    code, out = script(*base, env=env)
    assert code == 0 and "MISSING" not in out and "UNREADABLE" not in out and "DIFFERS" not in out, out
    assert f"here: {place}" in out and "setting SEQDB_TINYDB" in out and "tinydb_a3m.ffdata   300,000 bytes" in out, out
    # the views of two days are held to the published ones of those days (here: a made-up table of them); a day of their own has nothing to compare with
    assert re.search(r"ok\s+2016-05-04   2 entries, 3 chains, 3 distinct sequences: as published", out), out
    assert re.search(r"ok\s+2024-05-02   4 entries, 5 chains, 3 distinct sequences; no published view of this date", out) and "All data of" in out and "as published." in out, out
    code, out = script(*base, "--thorough", "--checksums", env=env)
    assert code == 0 and "SHA-256 as published" in out and out.count("the list of entries identical") == 2, out
    code, out = script(*base, "--setting", "closed-book", env=env)
    assert code == 0 and "needs no data" in out and "tinydb" not in out, out
    code, out = script(*base, "--setting", "sequence-only", env=env)
    assert code == 0 and "PDB views" not in out and "tinydb" in out, out

    # a file only its owner can read (how the BFD unpacks) is fine for its owner (for any other account: the test of another account, below)
    f = os.path.join(place, "tinydb_a3m.ffdata")
    os.chmod(f, 0o600)
    assert script(*base, env=env)[0] == 0
    os.chmod(f, 0o644)
    if os.getuid() != 0:                                                 # for the account of the command the file is really opened
        os.chmod(f, 0o000)
        code, out = script(*base, env=env)
        assert code == 1 and re.search(r"UNREADABLE\s+tinydb_a3m\.ffdata", out), out
        os.chmod(f, 0o644)
        # a directory above the data that the account may pass through and not list (a home directory of mode 711) is no barrier;
        # the directory a session is given must be listed as well
        for closed, state in ((data, "ok"), (place, "UNREADABLE")):
            os.chmod(closed, 0o311)
            try:
                code, out = script(*base, env=env)
            finally:
                os.chmod(closed, 0o755)
            assert (code == 0 and "UNREADABLE" not in out) if state == "ok" else (code == 1 and re.search(r"UNREADABLE\s+\S+tinydb\s+directory \S+tinydb \(d-wx--x--x\) cannot be listed", out)), out

    # another size, a missing file, a link that leads out of the directory
    with open(f, "a") as g:
        g.write("x")
    code, out = script(*base, env=env)
    assert code == 1 and re.search(r"DIFFERS\s+tinydb_a3m\.ffdata\s+300,001 bytes; the published file has 300,000", out), out
    with open(f, "w") as g:
        g.write("z" * 300000)                                            # the right size, other content: only the checksum tells
    assert script(*base, env=env)[0] == 0
    code, out = script(*base, "--checksums", env=env)
    assert code == 1 and "its SHA-256 is not" in out, out
    os.remove(f)
    outside = os.path.join(d, "elsewhere.ffdata")
    with open(outside, "w") as g:
        g.write("a" * 300000)
    os.symlink(outside, f)
    code, out = script(*base, env=env)
    assert code == 1 and re.search(r"LINK\s+tinydb_a3m\.ffdata", out) and "a session cannot follow it" in read(os.path.join(HERE, "check_data.py")), out
    os.remove(f)
    os.remove(os.path.join(place, "md5sums"))
    code, out = script(*base, env=env)
    assert code == 1 and re.search(r"MISSING\s+tinydb_a3m\.ffdata", out) and re.search(r"note\s+md5sums", out), out
    shutil.rmtree(place)
    code, out = script(*base, env=env)
    assert code == 1 and "the directory is not there: scripts/data/get_seqdb.py tinydb" in out, out


def test_check_data_looks_into_the_views():
    d = T.scratch("check_views")
    env, data, ds = world(d)
    assert script("make_pdb_views.py", "--dataset", ds, env=env)[0] == 0
    views = os.path.join(data, "pdb_views")
    base = ("check_data.py", "--dataset", ds, "--published", published(d))
    assert script(*base, "--thorough", env=env)[0] == 0
    # a structure file that lies in a view and is not in its list (here: of an entry released years after the view's date), and
    # a file that is no part of a view: a session reads the directory, so --thorough lists it; the quick check goes by the list
    late = views + "/2016-05-04/mmCIF/cc/3ccc.cif.gz"
    os.makedirs(os.path.dirname(late))
    os.link(os.path.join(data, "pdb_archive", "mmCIF", "cc", "3ccc.cif.gz"), late)
    code, out = script(*base, "--thorough", env=env)
    assert code == 1 and re.search(r"DIFFERS\s+2016-05-04\s+1 files lie in the view that are not part of it \(e\.g\. mmCIF/cc/3ccc\.cif\.gz\)", out) and out.count("DIFFERS") == 2, out
    assert script(*base, env=env)[0] == 0
    shutil.rmtree(os.path.dirname(late))
    with open(views + "/2016-05-05/notes.txt", "w") as f:
        f.write("left here by hand\n")
    code, out = script(*base, "--thorough", env=env)
    assert code == 1 and re.search(r"DIFFERS\s+2016-05-05\s+1 files lie in the view that are not part of it \(e\.g\. notes\.txt\)", out), out
    os.remove(views + "/2016-05-05/notes.txt")
    assert script(*base, "--thorough", env=env)[0] == 0
    # an entry of the view's own date in it: the one thing a view must never hold
    v = os.path.join(views, "2016-05-04")
    with open(v + "/entries.tsv", "a") as f:
        f.write("2bbb\t2016-05-04\tmmCIF/bb/2bbb.cif.gz\n")
    code, out = script(*base, env=env)
    assert code == 1 and re.search(r"DIFFERS\s+2016-05-04\s+1 entries released on or after 2016-05-04 are in the view \(e\.g\. 2bbb\)", out), out
    shutil.rmtree(v)
    code, out = script(*base, env=env)
    assert code == 1 and re.search(r"MISSING\s+2016-05-04", out) and "make_pdb_views.py" in out, out
    # a structure file that is gone, a symbolic link in place of one, a text file that is gone
    os.remove(views + "/2016-05-05/mmCIF/bb/2bbb.cif.gz")
    f = views + "/2024-05-02/mmCIF/cc/3ccc.cif.gz"
    os.remove(f)
    os.symlink(os.path.join(data, "pdb_archive", "mmCIF", "cc", "3ccc.cif.gz"), f)
    code, out = script(*base, env=env)
    assert re.search(r"MISSING\s+2016-05-05/mmCIF/bb/2bbb\.cif\.gz", out) and re.search(r"LINK\s+2024-05-02/mmCIF/cc/3ccc\.cif\.gz", out), out
    os.remove(views + "/2024-05-02/pdb_seqres_nr.fasta")
    code, out = script(*base, env=env)
    assert re.search(r"MISSING\s+2024-05-02/pdb_seqres_nr\.fasta", out), out


def test_check_data_answers_for_another_account():
    d = T.scratch("check_other")
    env, data, ds = world(d, seqdb=["tinydb"])
    place, table = tiny_database(data)
    assert script("make_pdb_views.py", "--dataset", ds, env=env)[0] == 0
    other = another_account(d)                                           # (skips where no other account could get to the tests' files at all)
    base = ("check_data.py", "--dataset", ds, "--table", table, "--published", published(d))
    code, out = script(*base, "--uid", f"{other}:{other}", "--thorough", env=env)
    assert code == 0 and f"uid {other}" in out and "All data of" in out, out
    # a file only its owner can read (how the BFD unpacks): fine for its owner, UNREADABLE for any other account
    f = os.path.join(place, "tinydb_a3m.ffdata")
    os.chmod(f, 0o600)
    assert script(*base, env=env)[0] == 0
    code, out = script(*base, "--uid", f"{other}:{other}", env=env)
    assert code == 1 and re.search(r"UNREADABLE\s+tinydb_a3m\.ffdata\s+mode -rw-------", out) and "chmod a+r" in out and "NOT READY" in out, out
    assert "tinydb_a3m.ffindex   100 bytes" in out, out                      # the others are still fine for that user
    os.chmod(f, 0o640)                                                   # readable by the group: a member of it can, a stranger cannot
    assert script(*base, "--uid", f"{other}:{os.stat(f).st_gid}", env=env)[0] == 0
    assert script(*base, "--uid", f"{other}:{other}", env=env)[0] == 1
    os.chmod(f, 0o644)
    # a directory on the way that others cannot enter
    os.chmod(os.path.join(data, "seqdb"), 0o700)
    code, out = script(*base, "--uid", f"{other}:{other}", env=env)
    assert code == 1 and "cannot be entered" in out and "seqdb (drwx------" in out, out
    # ... and one they may pass through without listing it (a home directory of mode 711): no barrier, a session reads what lies below.
    # The directory a session is given must be listed too.
    os.chmod(os.path.join(data, "seqdb"), 0o711)
    os.chmod(data, 0o711)
    code, out = script(*base, "--uid", f"{other}:{other}", env=env)
    assert code == 0 and "UNREADABLE" not in out, out
    os.chmod(os.path.join(data, "seqdb"), 0o755)
    os.chmod(data, 0o755)
    os.chmod(place, 0o711)
    code, out = script(*base, "--uid", f"{other}:{other}", env=env)
    assert code == 1 and re.search(r"UNREADABLE\s+\S+tinydb\s+directory \S+tinydb \(drwx--x--x, owner \d+:\d+\) cannot be listed", out), out
    os.chmod(place, 0o755)
    v = os.path.join(data, "pdb_views", "2016-05-04")
    os.chmod(v, 0o711)
    code, out = script(*base, "--uid", f"{other}:{other}", env=env)
    assert code == 1 and re.search(r"UNREADABLE\s+2016-05-04\s+directory \S+2016-05-04 \(drwx--x--x, owner \d+:\d+\) cannot be listed", out), out
    os.chmod(v, 0o755)
    os.chmod(v + "/mmCIF", 0o711)                                        # ... and so must every directory below it
    code, out = script(*base, "--uid", f"{other}:{other}", env=env)
    assert code == 1 and re.search(r"UNREADABLE\s+2016-05-04/mmCIF/aa/1aaa\.cif\.gz\s+directory \S+2016-05-04/mmCIF \(drwx--x--x, owner \d+:\d+\) cannot be listed", out), out
    os.chmod(v + "/mmCIF", 0o755)
    # a structure file only its owner can read: the view's file is the mirror's own file
    os.chmod(os.path.join(data, "pdb_archive", "mmCIF", "aa", "1aaa.cif.gz"), 0o600)
    code, out = script(*base, "--uid", str(other), "--thorough", env=env)
    assert code == 1 and re.search(r"UNREADABLE\s+2016-05-04/mmCIF/aa/1aaa\.cif\.gz", out), out


def test_a_view_is_held_to_the_published_view_of_its_date():
    d = T.scratch("check_published")
    env, data, ds = world(d)
    assert script("make_pdb_views.py", "--dataset", ds, env=env)[0] == 0
    # Beside the real table, the made-up views of two of its days hold 2 and 3 entries where the published ones hold 117,875 and more:
    # what a view cut from a mirror that did not finish looks like. Not a view made later with a few entries less: the check does not pass.
    code, out = script("check_data.py", "--dataset", ds, env=env)
    assert code == 1 and "All data of" not in out and re.search(r"NOT READY for .*: 2 DIFFERS\.", out), out
    assert re.search(r"DIFFERS\s+2016-05-04   2 entries, 3 chains, 3 distinct sequences; the published view has 117875 entries, 319667 chains, 77502 distinct sequences: "
                     r"fewer than 99 % of its entries\. The mirror the view was made from was not complete: \S+mirror_pdb\.py until no directory FAILED, then remove the view", out), out
    assert re.search(r"ok\s+2024-05-02   4 entries, 5 chains, 3 distinct sequences; no published view of this date", out), out
    # many more entries than the published view: a view made later has lost entries and gained next to none
    base = ("check_data.py", "--dataset", ds, "--published")
    code, out = script(*base, published(d, {DATES[0]: (1, 3, 3), DATES[1]: (3, 4, 3)}), env=env)
    assert code == 1 and re.search(r"DIFFERS\s+2016-05-04   2 entries, .*; the published view has 1 entries, 3 chains, 3 distinct sequences: more than 101 % of its entries", out), out
    assert re.search(r"ok\s+2016-05-05   3 entries, 4 chains, 3 distinct sequences: as published", out), out
    # the same entries and other chains (the wwPDB's sequence file has changed), or another list of as many entries: notes, the check passes
    code, out = script(*base, published(d, {DATES[0]: (2, 4, 3), DATES[1]: (3, 4, 3)}), "--thorough", env=env)
    assert code == 0 and re.search(r"note\s+2016-05-04   2 entries, 3 chains, 3 distinct sequences; the published view has 2 entries, 4 chains, 3 distinct sequences\n", out) and "1 notes" in out, out
    v = os.path.join(data, "pdb_views", "2016-05-05")
    with open(v + "/entries.tsv") as f:
        lines = f.read().replace("2016-01-06", "2016-01-07")             # a release date that the archive has since corrected
    with open(v + "/entries.tsv", "w") as f:
        f.write(lines)
    code, out = script(*base, published(d), "--thorough", env=env)
    assert code == 0 and re.search(r"note\s+2016-05-05   3 entries, .* \(the same counts, another list of entries\)", out), out
    code, out = script(*base, published(d), env=env)
    assert code == 0 and not re.search(r"^\s+note\s", out, re.M), out      # (only the checksum of --thorough tells)
    # where the lines are: a view of 199 entries is the published one of 201 with the entries withdrawn since, and not the one
    # of 202; it may be the one of 198, and is not the one of 197
    v = os.path.join(data, "pdb_views", "2016-05-04")
    shutil.rmtree(v)
    os.makedirs(v + "/mmCIF/zz")
    names = [f"{k:02d}zz" for k in range(1, 200)]
    for n in names:
        with open(f"{v}/mmCIF/zz/{n}.cif.gz", "wb") as f:
            f.write(gzip.compress(b"data_\n"))
    with open(v + "/entries.tsv", "w") as f:
        f.write("".join(f"{n}\t2016-01-06\tmmCIF/zz/{n}.cif.gz\n" for n in names))
    for n, text in (("README.txt", "(199 chains) (199 distinct sequences)\n"), ("pdb_seqres.fasta", ""), ("pdb_seqres_nr.fasta", "")):
        with open(os.path.join(v, n), "w") as f:
            f.write(text)
    code, out = script(*base, published(d, {DATES[0]: (201, 199, 199), DATES[1]: (3, 4, 3)}), env=env)
    assert code == 0 and re.search(r"note\s+2016-05-04   199 entries, .*; the published view has 201 entries", out), out
    code, out = script(*base, published(d, {DATES[0]: (202, 199, 199), DATES[1]: (3, 4, 3)}), env=env)
    assert code == 1 and re.search(r"DIFFERS\s+2016-05-04   199 entries, .*; the published view has 202 entries, .*: fewer than 99 % of its entries", out), out
    code, out = script(*base, published(d, {DATES[0]: (198, 199, 199), DATES[1]: (3, 4, 3)}), env=env)
    assert code == 0 and re.search(r"note\s+2016-05-04   199 entries, .*; the published view has 198 entries", out), out
    code, out = script(*base, published(d, {DATES[0]: (197, 199, 199), DATES[1]: (3, 4, 3)}), env=env)
    assert code == 1 and re.search(r"DIFFERS\s+2016-05-04   199 entries, .*; the published view has 197 entries, .*: more than 101 % of its entries", out), out


# ------------------------------------------------------------------------------------------------ the sequence databases
class Files(http.server.BaseHTTPRequestHandler):
    """A file server that can send parts of a file (curl takes up a broken download with them), and answers the questions
    of pdb_release_dates.py. `root`: the directory served; `asked`: every request seen; `cut`: {path: bytes} to break a download once."""
    root, asked, cut, known = None, [], {}, {}

    def log_message(self, *a):
        pass

    def do_HEAD(self):
        self.send_file(head=True)

    def do_GET(self):
        self.send_file()

    def send_file(self, head=False):
        path = os.path.join(self.root, self.path.lstrip("/"))
        type(self).asked.append((self.command, self.path, self.headers.get("Range")))
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        a, b = 0, size - 1
        m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "")
        if m:
            a, b = int(m.group(1)), int(m.group(2)) if m.group(2) else size - 1
            if a >= size:
                self.send_error(416)
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        if head:
            return
        with open(path, "rb") as f:
            f.seek(a)
            body = f.read(b - a + 1)
        stop = type(self).cut.pop(self.path, None)
        if stop is not None:                                             # a connection that breaks in the middle
            self.wfile.write(body[:stop])
            self.wfile.flush()
            self.connection.close()
            return
        self.wfile.write(body)

    def do_POST(self):
        ids = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["variables"]["ids"]
        type(self).asked.append(("POST", self.path, len(ids)))
        entries = [dict(rcsb_id=i, rcsb_accession_info=dict(initial_release_date=type(self).known[i] + "T00:00:00Z", deposit_date="2000-01-01T00:00:00Z"))
                   for i in ids if i in type(self).known]
        body = json.dumps(dict(data=dict(entries=entries))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def serve(root):
    handler = type("Served", (Files,), dict(root=root, asked=[], cut={}, known={}))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, handler, f"http://127.0.0.1:{server.server_address[1]}"


XML = """<?xml version="1.0" encoding="ISO-8859-1" ?>
<UniRef90 xmlns="http://uniprot.org/uniref" releaseDate="2016-04-13" version="2016_04">
<entry id="UniRef90_Q6GZX4" updated="2016-03-16">
<name>Cluster: Putative transcription factor 001R</name>
<property type="member count" value="2"/>
<property type="common taxon" value="Frog virus 3"/>
<representativeMember>
<dbReference type="UniProtKB ID" id="001R_FRG3G">
<property type="UniProtKB accession" value="Q6GZX4"/>
<property type="protein name" value="Putative transcription factor 001R"/>
</dbReference>
<sequence length="70" checksum="B4840739BF7D4121">
MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPS
EKGLIVGHFS
</sequence>
</representativeMember>
<member>
<dbReference type="UniProtKB ID" id="001R_FRG3K">
<property type="UniProtKB accession" value="X0X0X0"/>
</dbReference>
</member>
</entry>
<entry id="UniRef90_UPI0005C333A5" updated="2016-03-16">
<name>Cluster: PREDICTED: uncharacterized protein LOC100637079</name>
<property type="member count" value="1"/>
<representativeMember>
<dbReference type="UniParc ID" id="UPI0005C333A5">
</dbReference>
<sequence length="23" checksum="0000000000000000">
MSVEVLNRSQCKDAQPTLDFITL
</sequence>
</representativeMember>
</entry>
</UniRef90>
"""
FASTA = (">UniRef90_Q6GZX4 Putative transcription factor 001R\nMAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPS\nEKGLIVGHFS\n"
         ">UniRef90_UPI0005C333A5 PREDICTED: uncharacterized protein LOC100637079\nMSVEVLNRSQCKDAQPTLDFITL\n")


def add(tar, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.size, info.mode = len(data), mode
    tar.addfile(info, io.BytesIO(data))


def made_up_downloads(d):
    """Three archives as the real ones are built, served by a web server on this machine, and the table that describes them."""
    www = os.path.join(d, "www")
    os.makedirs(www)
    big = os.urandom(700000)                                             # large enough to be fetched in parts
    hh = {"hh_a3m.ffdata": big, "hh_a3m.ffindex": b"index\n", "hh.md5sums": b"sums\n"}
    with tarfile.open(os.path.join(www, "hh.tar.gz"), "w:gz") as t:      # a directory around the files; one file only its owner can read; a link
        d_info = tarfile.TarInfo("hh_2016")
        d_info.type, d_info.mode = tarfile.DIRTYPE, 0o700
        t.addfile(d_info)
        add(t, "hh_2016/hh_a3m.ffdata", hh["hh_a3m.ffdata"], 0o600)
        add(t, "hh_2016/hh_a3m.ffindex", hh["hh_a3m.ffindex"])
        add(t, "hh_2016/hh.md5sums", hh["hh.md5sums"])
        link = tarfile.TarInfo("hh_2016/hh_a3m_db")
        link.type, link.linkname = tarfile.SYMTYPE, "hh_a3m.ffdata"
        t.addfile(link)
    fa = b">one\nACDEFGHIKL\n>two\nMNPQRSTVWY\n" * 1000
    with gzip.open(os.path.join(www, "clusters.fa.gz"), "wb") as f:
        f.write(fa)
    inner = io.BytesIO()                                                 # the UniRef release: a tar that holds uniref90.tar, which holds the XML, compressed
    with tarfile.open(fileobj=inner, mode="w") as t:
        add(t, "uniref90.xml.gz", gzip.compress(XML.encode()))
        add(t, "README", b"UniProt Reference Clusters\n")
        add(t, "uniref90.release_note", b"Release: 2016_04\n")
        add(t, "uniref90.dtd", b"not wanted\n")
    with tarfile.open(os.path.join(www, "uniref.tar.gz"), "w:gz") as t:
        add(t, "uniref100.tar", b"another database, before the one wanted\n" * 100)
        add(t, "uniref90.tar", inner.getvalue())
        add(t, "uniref50.tar", b"and one after it\n" * 100)

    def rec(data):
        return [len(data), hashlib.sha256(data).hexdigest()]

    size = lambda n: os.path.getsize(os.path.join(www, n))
    count = b"sequences: 2\n"
    table = {"hh": dict(about="alignments", datasets=["tiny"], url="URL/hh.tar.gz", archive="hh.tar.gz", archive_bytes=size("hh.tar.gz"),
                        archive_sha256=hashlib.sha256(open(os.path.join(www, "hh.tar.gz"), "rb").read()).hexdigest(), how="tar",
                        files={k: rec(v) for k, v in hh.items() if k != "hh.md5sums"}, more={"hh.md5sums": rec(hh["hh.md5sums"])}, links={"hh_a3m_db": "hh_a3m.ffdata"}),
             "clusters": dict(about="one FASTA file", datasets=["tiny"], url="URL/gone.fa.gz", mirrors=["URL/clusters.fa.gz"], archive="clusters.fa.gz", archive_bytes=size("clusters.fa.gz"),
                              how="gunzip", files={"clusters.fa": rec(fa)}),
             "uniref90": dict(about="FASTA from XML", datasets=["tiny"], url="URL/uniref.tar.gz", archive="uniref.tar.gz", archive_bytes=size("uniref.tar.gz"), how="uniref90-xml",
                              files={"uniref90.fasta": rec(FASTA.encode())},
                              more={"README": rec(b"UniProt Reference Clusters\n"), "uniref90.release_note": rec(b"Release: 2016_04\n"), "COUNT": rec(count)})}
    for db in table.values():
        db["bytes"] = sum(v[0] for v in {**db["files"], **db.get("more", {})}.values())
    return www, table


def write_table(d, table, url):
    path = os.path.join(d, "table.json")
    with open(path, "w") as f:
        f.write(json.dumps(table).replace("URL/", url + "/"))
    return path


def test_get_seqdb_downloads_unpacks_makes_readable_and_checks():
    need("curl", "tar", "gzip", "bash", "grep", "awk")
    d = T.scratch("seqdb")
    env, data, ds = world(d, seqdb=["hh", "clusters", "uniref90"])
    www, table = made_up_downloads(d)
    server, handler, url = serve(www)
    try:
        path = write_table(d, table, url)
        base = ("get_seqdb.py", "--dataset", ds, "--table", path)
        code, out = script(*base, "--dry-run", env=env)
        assert code == 0 and "would download, unpack (uniref90-xml)" in out and not os.path.exists(os.path.join(data, "seqdb")) and not handler.asked, out
        code, out = script(*base, "--check-remote", env=env)
        assert code == 1 and out.count("as recorded") == 3 and "no answer" in out and all(x[0] == "HEAD" for x in handler.asked), out       # the address that is gone is said
        old = os.umask(0o077)
        try:
            code, out = script(*base, "--checksums", env=env)
        finally:
            os.umask(old)
        assert code == 0 and "all there" in out, out
        seq = os.path.join(data, "seqdb")
        # the archive's directory is gone, its files are in the database's directory, the link came along
        assert sorted(os.listdir(seq + "/hh")) == ["hh.md5sums", "hh_a3m.ffdata", "hh_a3m.ffindex", "hh_a3m_db"], os.listdir(seq + "/hh")
        assert os.readlink(seq + "/hh/hh_a3m_db") == "hh_a3m.ffdata" and os.path.getsize(seq + "/hh/hh_a3m.ffdata") == 700000
        # readable by every user, whatever the archive and the umask said (the lesson of the BFD)
        for n in ("hh/hh_a3m.ffdata", "hh/hh_a3m.ffindex", "clusters/clusters.fa", "uniref90/uniref90.fasta", "uniref90/README", "uniref90/COUNT"):
            assert mode(os.path.join(seq, n)) == 0o644, (n, oct(mode(os.path.join(seq, n))))
        for n in ("hh", "clusters", "uniref90", "."):
            assert mode(os.path.join(seq, n)) == 0o755, n
        # the address that is gone was passed over for the second one
        assert "that did not give the whole file" in out and os.path.getsize(seq + "/clusters/clusters.fa") == 32000, out
        # the XML of the UniRef release became FASTA: the representative sequence of every cluster, its lines as in the XML
        assert read(seq + "/uniref90/uniref90.fasta") == FASTA
        assert read(seq + "/uniref90/COUNT") == "sequences: 2\n" and read(seq + "/uniref90/README") == "UniProt Reference Clusters\n"
        assert sorted(os.listdir(seq + "/uniref90")) == ["COUNT", "README", "uniref90.fasta", "uniref90.release_note"]
        assert sorted(os.listdir(os.path.join(data, "downloads"))) == ["clusters.fa.gz", "hh.tar.gz", "uniref.tar.gz"]       # archives are kept
        # a second call fetches nothing; the check of the data is content
        before = len(handler.asked)
        code, out = script(*base, env=env)
        assert code == 0 and out.count("left alone") == 3 and len(handler.asked) == before, out
        code, out = script("check_data.py", "--dataset", ds, "--table", path, "--setting", "sequence-only", "--checksums", env=env)
        assert code == 0 and "SHA-256 as published" in out, out
        # a damaged file is found and the database is made again from the kept archive, without a download
        with open(seq + "/hh/hh_a3m.ffindex", "a") as f:
            f.write("damage")
        code, out = script(*base, "--delete-archives", env=env)
        assert code == 0 and "the archive is there" in out and len(handler.asked) == before, out
        assert os.path.getsize(seq + "/hh/hh_a3m.ffindex") == 6 and "hh.tar.gz" not in os.listdir(os.path.join(data, "downloads"))
        # an archive that is not the published one is refused
        table["hh"]["archive_sha256"] = "0" * 64
        shutil.rmtree(seq + "/hh")
        code, out = script("get_seqdb.py", "hh", "--table", write_table(d, table, url), "--data", os.path.join(d, "elsewhere"), env=env)
        assert code != 0 and "not the file of the published results" in out and not os.path.exists(os.path.join(d, "elsewhere", "seqdb", "hh")), out
    finally:
        server.shutdown()


def test_a_download_that_breaks_is_taken_up_and_a_slow_server_is_asked_in_pieces():
    need("curl", "tar", "gzip")
    d = T.scratch("seqdb_parts")
    env, data, ds = world(d, seqdb=["hh"])
    www, table = made_up_downloads(d)
    server, handler, url = serve(www)
    try:
        path = write_table(d, table, url)
        handler.cut["/hh.tar.gz"] = 100000                               # the first answer ends after 100,000 bytes
        code, out = script("get_seqdb.py", "hh", "--table", path, "--data", data, env=env)
        assert code == 0, out
        ranges = [x[2] for x in handler.asked if x[1] == "/hh.tar.gz" and x[0] == "GET"]
        assert ranges[0] is None and any(r and r.startswith("bytes=100000-") for r in ranges[1:]), ranges      # went on where it stopped
        assert os.path.getsize(os.path.join(data, "seqdb", "hh", "hh_a3m.ffdata")) == 700000
        other = os.path.join(d, "data2")
        handler.asked.clear()
        code, out = script("get_seqdb.py", "hh", "--table", path, "--data", other, "--parts", "4", env=env)
        assert code == 0 and "in 4 pieces at a time" in out, out
        ranges = sorted(x[2] for x in handler.asked if x[1] == "/hh.tar.gz" and x[0] == "GET")
        assert len(ranges) == 4 and all(r and r.startswith("bytes=") for r in ranges), ranges
        with open(os.path.join(other, "downloads", "hh.tar.gz"), "rb") as f, open(os.path.join(www, "hh.tar.gz"), "rb") as g:
            assert f.read() == g.read()
        # not enough room is said before anything is fetched
        table["hh"]["bytes"] = 10 ** 18
        handler.asked.clear()
        code, out = script("get_seqdb.py", "hh", "--table", write_table(d, table, url), "--data", os.path.join(d, "data3"), env=env)
        assert code == 1 and "NOT ENOUGH DISK" in out and not handler.asked, out
    finally:
        server.shutdown()


def test_a_download_that_brings_nothing_is_not_taken_for_the_archive():
    need("curl", "tar", "gzip")
    d = T.scratch("seqdb_nothing")
    env, data, ds = world(d, seqdb=["hh"])
    www, table = made_up_downloads(d)
    server, handler, url = serve(www)
    try:
        # the table has no size for the archive (as for one real database), and the address answers "not found"
        table["hh"].update(archive_bytes=None, archive_sha256=None, url="URL/gone.tar.gz")
        archive, there = os.path.join(data, "downloads", "hh.tar.gz"), os.path.join(data, "seqdb", "hh", "hh_a3m.ffdata")
        get = lambda: script("get_seqdb.py", "hh", "--table", write_table(d, table, url), "--data", data, env=env)
        code, out = get()
        assert code != 0 and "could not download" in out and "Traceback" not in out and not os.path.exists(archive) and not os.path.exists(there), out
        # an empty archive (what an earlier version of this program made of such a download) is not the archive either
        open(archive, "wb").close()
        code, out = get()
        assert code != 0 and "could not download" in out and "the archive is there" not in out and "Traceback" not in out, out
        code, out = script("get_seqdb.py", "hh", "--table", write_table(d, table, url), "--data", data, "--dry-run", env=env)
        assert code == 0 and "(there already)" not in out, out
        # the address serves the file again: the same command gets it
        table["hh"]["url"] = "URL/hh.tar.gz"
        code, out = get()
        assert code == 0 and os.path.getsize(there) == 700000 and os.path.getsize(archive) == os.path.getsize(os.path.join(www, "hh.tar.gz")), out
        # an archive that is there and cut, with no size in the table: the size the server states tells, and the command says what to do
        shutil.rmtree(os.path.dirname(there))
        with open(archive, "r+b") as f:
            f.truncate(100000)
        code, out = get()
        assert code != 0 and "has 100000 bytes" in out and "is not the whole file. Remove it" in out and "Traceback" not in out and not os.path.exists(there), out
        # no size from anywhere (the server states none) and a transfer that ends early for good: only unpacking tells, and says what to do
        os.remove(archive)
        keep = handler.do_HEAD
        handler.do_HEAD = lambda self: self.send_error(405)
        shutil.copy(os.path.join(www, "hh.tar.gz"), os.path.join(www, "whole"))
        with open(os.path.join(www, "hh.tar.gz"), "r+b") as f:
            f.truncate(100000)
        code, out = get()
        assert code != 0 and "could not be unpacked" in out and "remove it and give the command again" in out and "Traceback" not in out and not os.path.exists(there), out
        handler.do_HEAD = keep
        shutil.copy(os.path.join(www, "whole"), os.path.join(www, "hh.tar.gz"))
        os.remove(archive)                                               # as the message says
        code, out = get()
        assert code == 0 and os.path.getsize(there) == 700000, out
        # an archive that is there, whole: where a server states its size it is held to that, where none does it is taken as it is
        shutil.rmtree(os.path.dirname(there))
        handler.asked.clear()
        code, out = get()
        assert code == 0 and "the archive is there" in out and "as large as the server's file" in out and [x[0] for x in handler.asked] == ["HEAD"], (handler.asked, out)
        shutil.rmtree(os.path.dirname(there))
        handler.do_HEAD = lambda self: self.send_error(405)
        code, out = get()
        assert code == 0 and "no server states it: taken as it is" in out and os.path.getsize(there) == 700000, out
        # a server that answers the question with a length of 0 (some do, without the file) states no size either: the
        # archive on the disk is taken as it is, and one that is not there is downloaded
        def no_length(self):
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        handler.do_HEAD = no_length
        shutil.rmtree(os.path.dirname(there))
        code, out = get()
        assert code == 0 and "no server states it: taken as it is" in out and "Traceback" not in out and os.path.getsize(there) == 700000, out
        shutil.rmtree(os.path.dirname(there))
        os.remove(archive)
        code, out = get()
        assert code == 0 and "Traceback" not in out and os.path.getsize(there) == 700000 and os.path.getsize(archive) == os.path.getsize(os.path.join(www, "hh.tar.gz")), out
    finally:
        server.shutdown()


def test_pieces_of_an_interrupted_download_are_used_only_where_they_belong():
    need("curl", "tar", "gzip")
    d = T.scratch("seqdb_pieces")
    env, data, ds = world(d, seqdb=["hh"])
    www, table = made_up_downloads(d)
    server, handler, url = serve(www)
    try:
        table["hh"]["archive_sha256"] = None                             # as for four of the five real databases: nothing but unpacking would tell a wrong archive of the right size
        path = write_table(d, table, url)
        with open(os.path.join(www, "hh.tar.gz"), "rb") as f:
            whole = f.read()
        step = -(-len(whole) // 4)
        spans = [(i * step, min(len(whole), (i + 1) * step) - 1) for i in range(4)]
        half = lambda a, b: whole[a:a + (b - a + 1) // 2]

        def interrupted(name):
            """A data directory as a call with --parts 4 leaves it when it is stopped half way: the first half of every piece,
            under the bytes the piece holds; and the same as an earlier version of this program named them, by number."""
            downloads = os.path.join(d, name, "downloads")
            os.makedirs(downloads)
            for i, (a, b) in enumerate(spans):
                for piece in (f"hh.tar.gz.part.{a}-{b}", f"hh.tar.gz.part.{i}"):
                    with open(os.path.join(downloads, piece), "wb") as f:
                        f.write(half(a, b))
            return os.path.join(d, name), downloads

        def got(downloads):
            with open(os.path.join(downloads, "hh.tar.gz"), "rb") as f:
                return f.read()

        # with another number of pieces, the bytes that are there lie at other places of the file: they are not taken for the
        # beginnings of the new pieces (that gave an archive of the right size and the wrong content, for good)
        fewer, downloads = interrupted("fewer")
        code, out = script("get_seqdb.py", "hh", "--table", path, "--data", fewer, "--parts", "2", env=env)
        assert code == 0 and got(downloads) == whole and os.listdir(downloads) == ["hh.tar.gz"], (os.listdir(downloads), out)
        assert os.path.getsize(os.path.join(fewer, "seqdb", "hh", "hh_a3m.ffdata")) == 700000
        # the same command again: every piece goes on where it stopped
        again, downloads = interrupted("again")
        handler.asked.clear()
        code, out = script("get_seqdb.py", "hh", "--table", path, "--data", again, "--parts", "4", env=env)
        ranges = sorted(x[2] for x in handler.asked if x[1] == "/hh.tar.gz" and x[0] == "GET")
        assert code == 0 and ranges == sorted(f"bytes={a + (b - a + 1) // 2}-{b}" for a, b in spans), (ranges, out)
        assert got(downloads) == whole and os.listdir(downloads) == ["hh.tar.gz"], os.listdir(downloads)
        # and a call in one piece leaves none of them behind
        one, downloads = interrupted("one")
        code, out = script("get_seqdb.py", "hh", "--table", path, "--data", one, env=env)
        assert code == 0 and got(downloads) == whole and os.listdir(downloads) == ["hh.tar.gz"], (os.listdir(downloads), out)
    finally:
        server.shutdown()


def test_the_room_is_reckoned_for_all_databases_together():
    need("curl", "tar", "gzip")
    d = T.scratch("seqdb_room")
    env, data, ds = world(d, seqdb=["hh", "clusters"])
    www, table = made_up_downloads(d)
    server, handler, url = serve(www)
    try:
        free = shutil.disk_usage(d).free
        for name in ("hh", "clusters"):
            table[name]["bytes"] = int(0.6 * free)                       # each fits the disk by itself; the two together do not
        base = ("get_seqdb.py", "--dataset", ds, "--table", write_table(d, table, url))
        code, out = script(*base, "--dry-run", env=env)
        assert code == 1 and out.count("would download") == 1 and out.count("NOT ENOUGH DISK") == 1 and "NOT DONE: clusters" in out and not handler.asked, out
        assert re.search(r" clusters: [^\n]*\n[^\n]*\n[^\n]*; free there after the databases before: [^\n]*\n[^\n]*NOT ENOUGH DISK", out) and " together: " in out, out
        assert re.search(r" hh: [^\n]*\n[^\n]*\n[^\n]*; free there: ", out), out
        assert not os.path.exists(os.path.join(data, "seqdb")) and not os.path.exists(os.path.join(data, "downloads"))
        # the run itself says so before it fetches anything, and does what fits
        code, out = script(*base, env=env)
        assert code == 1 and out.index("NOT ENOUGH DISK") < out.index("downloading") and "NOT DONE: clusters" in out, out
        assert os.path.isfile(os.path.join(data, "seqdb", "hh", "hh_a3m.ffdata")) and not os.path.exists(os.path.join(data, "seqdb", "clusters")), out
        assert not [x for x in handler.asked if x[1] != "/hh.tar.gz"], handler.asked
        # an archive whose exact size the table does not have counts with the rough one it has ...
        handler.asked.clear()
        table["hh"].update(archive_bytes=None, archive_sha256=None, archive_bytes_about=int(0.6 * free))
        other = ("get_seqdb.py", "hh", "--data", os.path.join(d, "data2"), "--dry-run", "--table")
        code, out = script(*other, write_table(d, table, url), env=env)
        assert code == 1 and "archive about " in out and "NOT ENOUGH DISK" in out and not handler.asked, out
        # ... and for nothing where it has none
        del table["hh"]["archive_bytes_about"]
        code, out = script(*other, write_table(d, table, url), env=env)
        assert code == 0 and "archive size not recorded" in out and "would download" in out and not handler.asked, out
    finally:
        server.shutdown()


# ------------------------------------------------------------------------------------------------ the mirror and the release dates
def test_the_mirror_copies_directories_unmodified_and_readable():
    need("rsync")
    d = T.scratch("mirror")
    env, data, ds = world(d)
    site = os.path.join(data, "pdb_archive", "mmCIF")                    # the made-up archive stands for a site
    os.utime(os.path.join(site, "aa", "1aaa.cif.gz"), (1_000_000_000, 1_000_000_000))
    os.chmod(os.path.join(site, "aa", "1aaa.cif.gz"), 0o600)
    dest = os.path.join(d, "copy")
    old = os.umask(0o077)
    try:
        code, out = script("mirror_pdb.py", "--archive", dest, "--source", site, "--only", "aa,bb,zz", env=env)
    finally:
        os.umask(old)
    assert code == 0 and "2 directories up to date (2 files), 1 not at the sites" in out, out
    f = os.path.join(dest, "mmCIF", "aa", "1aaa.cif.gz")
    assert sorted(os.listdir(os.path.join(dest, "mmCIF"))) == ["aa", "bb"]
    assert open(f, "rb").read() == open(os.path.join(site, "aa", "1aaa.cif.gz"), "rb").read() and int(os.stat(f).st_mtime) == 1_000_000_000
    assert mode(f) == 0o644 and mode(os.path.dirname(f)) == 0o755 and mode(os.path.join(dest, "mmCIF")) == 0o755 and mode(dest) == 0o755, oct(mode(f))
    assert os.path.isfile(os.path.join(dest, "mirror_logs", "aa.log"))
    code, out = script("mirror_pdb.py", "--archive", dest, "--dry-run", env=env)
    assert code == 0 and out.count("rsync -rlt") == 3 and "rsync.rcsb.org::ftp_data/structures/divided/mmCIF/00/" in out and "1296 directories" in out, out
    code, out = script("mirror_pdb.py", "--archive", dest, "--only", "abc", env=env)
    assert code != 0 and "not two-character directory names" in out, out


def test_release_dates_are_asked_once_per_entry_and_the_table_is_continued():
    d = T.scratch("dates")
    env, data, ds = world(d)
    www = os.path.join(d, "www")
    os.makedirs(www)
    ids = [f"{k}ABC" for k in range(1, 8)]
    with gzip.open(os.path.join(www, "current_file_holdings.json.gz"), "wt") as f:
        json.dump({i: {"mmcif": ["/x"]} for i in ids}, f)
    shutil.copy(os.path.join(data, "pdb_archive", "pdb_seqres.txt.gz"), os.path.join(www, "pdb_seqres.txt.gz"))
    server, handler, url = serve(www)
    try:
        handler.known = {i: f"201{k}-01-0{k + 1}" for k, i in enumerate(ids[:6])}       # the service knows six of the seven
        arch = os.path.join(d, "archive")
        base = ("pdb_release_dates.py", "--archive", arch, "--service", url + "/graphql", "--files", url, "--batch", "3", "--jobs", "2")
        code, out = script(*base, "--dry-run", env=env)
        assert code == 0 and not os.path.exists(arch) and not handler.asked, out
        code, out = script(*base, env=env)
        assert code == 1 and "1 entries of the holdings list got NO ANSWER" in out, out                # the seventh: said, and not silently dropped
        rows = [x.split("\t") for x in read(os.path.join(arch, "release_dates.tsv")).splitlines()]
        assert rows == [[i.lower(), handler.known[i], "2000-01-01"] for i in ids[:6]], rows
        assert sorted(os.listdir(arch)) == ["current_file_holdings.json.gz", "pdb_seqres.txt.gz", "release_dates.tsv"]
        assert sorted(x[2] for x in handler.asked if x[0] == "POST") == [1, 3, 3]
        handler.asked.clear()
        handler.known[ids[6]] = "2020-02-02"
        code, out = script(*base, env=env)
        assert code == 0 and "7 entries" in out, out
        assert [x for x in handler.asked if x[0] == "POST"] == [("POST", "/graphql", 1)] and not [x for x in handler.asked if x[0] == "GET"]       # only what was missing
        assert read(os.path.join(arch, "release_dates.tsv")).splitlines()[-1] == "7abc\t2020-02-02\t2000-01-01"
    finally:
        server.shutdown()


# ------------------------------------------------------------------------------------------------ the tables of the repository
def test_the_tables_agree_with_the_datasets():
    from dfbench import datasets
    table = {k: v for k, v in json.load(open(os.path.join(HERE, "seqdb.json"))).items() if not k.startswith("_")}
    for name in datasets.names():
        for db in datasets.info(name)["seqdb"]:
            assert db["name"] in table and name in table[db["name"]]["datasets"], (name, db["name"])
    for name, db in table.items():
        every = {**db["files"], **db.get("more", {})}
        assert db["bytes"] == sum(v[0] for v in every.values()), name
        assert db.get("archive_bytes") or db.get("archive_bytes_about"), f"{name}: an archive without a size, exact or rough, counts for nothing when the room is reckoned"
        assert all(re.fullmatch(r"[0-9a-f]{64}", v[1]) for v in every.values()), name
        assert db["url"].startswith("https://") and db["how"] in ("tar", "gunzip", "uniref90-xml") and db["archive"], name
        assert all(t in db["files"] for t in db.get("links", {}).values()), name
    assert sum(db["bytes"] for db in table.values() if "casp16" in db["datasets"]) == 2_312_116_486_789
    rows = [x.split("\t") for x in read(os.path.join(HERE, "pdb_views_published.tsv")).splitlines()]
    head, rows = rows[0], rows[1:]
    assert head == ["date", "datasets", "entries", "chains", "distinct_sequences", "newest_entry", "sha256_of_entries_tsv"]
    by = {r[0]: r for r in rows}
    assert [r[0] for r in rows] == sorted(by) and len(by) == len(rows)
    for name in ("casp16", "casp12"):
        dates = datasets.release_dates(name)
        assert all(d in by and name in by[d][1].split(",") for d in dates), name
        counts = [int(by[d][2]) for d in dates]
        assert counts == sorted(counts) and all(by[d][5] < d for d in dates), name        # later views hold more; the newest entry is older than the view's date
    assert len(by) == 63 and by["2024-05-30"][2:5] == ["220341", "815182", "149198"]


def test_every_script_explains_itself():
    for name in ("make_pdb_views.py", "mirror_pdb.py", "pdb_release_dates.py", "get_seqdb.py", "check_data.py"):
        code, out = script(name, "--help")
        assert code == 0 and "scripts/data/" + name in out and "docs/data.md" in out, (name, out[:300])
    code, out = script("get_seqdb.py", "--list")
    assert code == 0 and all(n in out for n in ("UniRef30_2023_02", "bfd", "mgnify", "uniprot20_2016_02", "uniref90_2016_04")), out


if __name__ == "__main__":
    T.main(globals())
