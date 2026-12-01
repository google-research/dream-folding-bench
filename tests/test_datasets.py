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
"""The datasets and the task text.

    python -m pytest tests/test_datasets.py        or        python tests/test_datasets.py

Both published sets load and are whole (targets, evaluation units, numbering, classes, a reference path for every unit;
the reference files themselves are not in the repository, so their presence is checked only where they are). The page
of CASP16 names the three references that are the organisers' files less one residue. Every
setting of every set has a task text. Eight task texts are held to their checksums, since a text that differs by a
letter is another test: the texts of the six kinds of run that are published, each with the checksum every published
run of its kind recorded (read from results/published), and the texts this code gives two further kinds. The page of
the task text (prompts/README.md) gives the same eight and marks the same six. A dataset can also be a directory given
by path.
"""
import hashlib
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

from dfbench import config as C  # noqa: E402
from dfbench import datasets, tasktext  # noqa: E402

SETS = {"casp16": dict(targets=53, units=75, classes={"easy": 25, "medium": 42, "hard": 8}, order=["easy", "medium", "hard"], year="2024"),
        "casp12": dict(targets=41, units=56, classes={"TBM": 28, "FM/TBM": 8, "FM": 20}, order=["TBM", "FM/TBM", "FM"], year="2016")}
# (dataset, setting, evaluators) -> the checksum of the task text this code gives a run of that kind.
# PUBLISHED: the six kinds of run that are published. Their checksums are the ones those runs recorded (run.json `prompt_md5`).
PUBLISHED = {("casp16", "open-book", "geometry,physics"): "e634e596729c55310173aeefd5050018",
             ("casp16", "closed-book", "geometry,physics"): "60f8b014ee5cbfe608eb3fc6353d1300",
             ("casp16", "open-book", ""): "2765c3e66fde8e94700dd0a026f33469",
             ("casp16", "open-book", "rosetta"): "37a3312ad99920e01f1a25eef0490bf5",
             ("casp16", "closed-book", "rosetta"): "1a19c2e636d017f3342375a09aaa5665",
             ("casp12", "open-book", "geometry,physics"): "2b54b1864fffdd20eb8206f36613ed2f"}
# TEXTS: those six and two kinds of which no run is published. Their texts are held here as this code gives them, so that
# they do not change unseen either.
TEXTS = {**PUBLISHED, ("casp12", "sequence-only", "geometry,physics"): "03044592e440b78084cf2ad4295282d5",
         ("casp12", "closed-book", "geometry,physics"): "60f8b014ee5cbfe608eb3fc6353d1300"}


def test_both_sets_are_there():
    assert set(SETS) <= set(datasets.names()), datasets.names()
    assert C.DATASET in SETS and C.SETTING in datasets.SETTINGS and set(datasets.SETTINGS) == {"open-book", "closed-book", "sequence-only"}


def test_every_target_and_unit_is_whole():
    for name, want in SETS.items():
        recs = datasets.load(name)
        units = [u for r in recs for u in r["units"]]
        assert len(recs) == want["targets"] and len(units) == want["units"], f"{name}: {len(recs)} targets, {len(units)} units"
        assert len({r["target"] for r in recs}) == len(recs) and len({u["unit"] for u in units}) == len(units), f"{name}: an id twice"
        root = datasets.directory(name)
        for r in recs:
            assert re.fullmatch(r"[A-Z]+", r["sequence"]) and len(r["sequence"]) == r["length"] == len(r["numbering"]), r["target"]
            assert re.fullmatch(want["year"] + r"-\d\d-\d\d", r["release_date"]), f"{r['target']}: released {r['release_date']}"
            scored = {n for n in r["numbering"] if n is not None}
            assert r["units"], f"{r['target']} has no evaluation unit"
            for u in r["units"]:
                assert u["unit"].startswith(r["target"] + "-"), u["unit"]
                assert u["ranges"] and all(len(x) == 2 and x[0] <= x[1] for x in u["ranges"]), u["unit"]
                assert all(a in scored and b in scored for a, b in u["ranges"]), f"{u['unit']}: its ranges lie outside the numbering of {r['target']}"
                assert u["reference_path"] == os.path.join(root, u["reference"]) and os.path.isabs(u["reference_path"]), u["unit"]
                assert os.path.dirname(u["reference_path"]) == os.path.join(root, "references") and u["reference_path"].endswith(u["unit"] + ".pdb"), u["reference_path"]
        dates = datasets.release_dates(name)
        assert dates == sorted({r["release_date"] for r in recs}) and len(dates) > 1


def test_the_reference_structures_where_they_are():
    here = [n for n in SETS if not datasets.missing_references(n)]
    if not here:
        T.skip("the reference structures are not on this machine (they are not in the repository: datasets/<name>/build)")
    from dfbench.scoring.pdbio import read_pdb
    for name in here:
        for r in datasets.load(name):
            numbers = set(r["numbering"])
            for u in r["units"]:
                res = read_pdb(u["reference_path"])
                inside = [x for x in res if any(a <= x["resnum"] <= b for a, b in u["ranges"])]
                assert res and len(inside) == len(res), f"{u['unit']}: the reference has residues outside the unit's ranges"
                assert {x["resnum"] for x in res} <= numbers, f"{u['unit']}: the reference has residue numbers the target's sequence does not have"
                if "residues" in u:
                    assert len(res) == u["residues"], f"{u['unit']}: {len(res)} residues in the reference, {u['residues']} in the set"


# The three units of CASP16 whose reference is not the organisers' file as it is: (the residue that file has besides the
# ranges of the organisers' domain table, the residues the organisers evaluated (their NP), the residues of the reference).
LESS_ONE = {"T1228v1-D3": (300, 170, 169), "T1228v2-D3": (300, 170, 169), "T1267s2-D1": (482, 464, 463)}


def test_the_page_of_casp16_names_the_references_that_are_not_the_organisers_files_as_they_are():
    """The page said that all 75 references are the organisers' own domain files. Three of those files have one residue
    outside the ranges the organisers' domain table gives the unit, which the organisers evaluated; the build trims every
    reference to the ranges, so these three are the organisers' files less that residue."""
    with open(os.path.join(T.REPO, "datasets", "casp16", "README.md")) as f:
        page = f.read()
    assert "all 75 are the organisers' own domain-trimmed target files" not in page
    rows = {c[0]: c[1:] for c in ([x.strip() for x in line.strip().strip("|").split("|")] for line in page.split("\n") if line.startswith("| T1")) if c[0] in LESS_ONE}
    units = {u["unit"]: u for r in datasets.load("casp16") for u in r["units"]}
    assert sorted(rows) == sorted(LESS_ONE), f"the page has a row for each of the three units: {sorted(rows)}"
    for unit, (besides, theirs, ours) in LESS_ONE.items():
        ranges, residue, evaluated, reference = rows[unit]
        u = units[unit]
        assert ranges == ", ".join(f"{a}-{b}" for a, b in u["ranges"]) and residue.split()[0] == str(besides) and (int(evaluated), int(reference)) == (theirs, ours), (unit, rows[unit])
        # the set agrees: the residue lies right beside the unit's ranges, not in them, and the reference has one residue fewer than the organisers evaluated
        assert u["residues"] == ours == theirs - 1 and not any(a <= besides <= b for a, b in u["ranges"]) and any(besides in (a - 1, b + 1) for a, b in u["ranges"]), u
    assert "72 are those files as they are" in page and len(units) - len(LESS_ONE) == 72
    if not datasets.missing_references("casp16"):                         # ... and so do the references, where they are on this machine
        from dfbench.scoring.pdbio import read_pdb
        for unit, (besides, _, ours) in LESS_ONE.items():
            numbers = [x["resnum"] for x in read_pdb(units[unit]["reference_path"])]
            assert len(numbers) == ours and besides not in numbers, f"{unit}: {len(numbers)} residues in the reference"


def test_classes_settings_and_sequence_databases():
    for name, want in SETS.items():
        info = datasets.info(name)
        assert info["name"] == name and info["settings"] == list(datasets.SETTINGS), info
        by, order = datasets.classes(name)
        counts = {c: sum(1 for v in by.values() if v == c) for c in order}
        assert order == want["order"] and counts == want["classes"] and len(by) == want["units"], f"{name}: {counts}"
        dbs = datasets.seqdb(name)
        assert dbs and all(k.startswith("seqdb/") and os.path.isabs(v) for k, v in dbs.items()), dbs
        assert len({d["key"] for d in info["seqdb"]}) == len(info["seqdb"]) == len(dbs)
        date = datasets.release_dates(name)[0]
        assert datasets.pdb_view(name, date) == os.path.join(C._p(info.get("pdb_views", "PDB_VIEWS"), C.PDB_VIEWS), date)
    ids = {r["target"] for r in datasets.load("casp16")}
    v0 = datasets.subset("casp16", "v0")
    assert len(v0) == 20 and len(set(v0)) == 20 and set(v0) <= ids
    for bad in (lambda: datasets.subset("casp16", "no-such-subset"), lambda: datasets.load("no-such-dataset")):
        try:
            bad()
            assert False, "a name that does not exist must be refused"
        except SystemExit as ex:
            assert "no" in str(ex)


def test_the_task_texts_have_their_checksums():
    seen = {}
    for (name, setting, evaluators), md5 in TEXTS.items():
        text = tasktext.task_text(name, setting, [e for e in evaluators.split(",") if e])
        which = "the published one" if (name, setting, evaluators) in PUBLISHED else "the one held in this test"
        assert tasktext.checksum(text) == md5 == hashlib.md5(text.encode()).hexdigest(), f"{name}, {setting}, evaluator {evaluators or 'none'}: the task text is not {which}"
        seen.setdefault(md5, set()).add((setting, evaluators))
    assert all(len(v) == 1 for v in seen.values()), "two kinds of run share a task text only where the sets do: the closed-book text names no data"
    assert C.EVALUATORS_DEFAULT == "geometry,physics"


def test_the_kinds_called_published_are_the_kinds_of_the_published_runs():
    from dfbench.report import runs as R
    root = os.path.join(T.REPO, "results", "published")
    if not os.path.isdir(root):
        T.skip("the copies of the published runs are not in this checkout (results/published)")
    runs, unread = R.find([root])
    recorded = {}
    for r in runs:
        recorded.setdefault((r.test.dataset, r.test.setting, ",".join(r.test.evaluators)), set()).add(r.test.checksum)
    # every published run is of one of the six kinds and recorded that kind's checksum, and each of the six has runs: a kind
    # that is only held above (TEXTS) is not called published anywhere in this file
    assert runs and not unread and recorded == {kind: {md5} for kind, md5 in PUBLISHED.items()}, f"the kinds of run in results/published, with the task texts they recorded: {recorded}"
    assert len(TEXTS) == 8 and set(TEXTS) - set(PUBLISHED) == {("casp12", "sequence-only", "geometry,physics"), ("casp12", "closed-book", "geometry,physics")}


def test_the_page_of_the_task_text_gives_these_checksums_and_marks_the_published_kinds():
    with open(os.path.join(T.REPO, "prompts", "README.md")) as f:
        rows = [[c.strip().strip("`") for c in line.strip().strip("|").split("|")] for line in f if line.startswith("| casp")]
    assert all(len(r) == 5 for r in rows), rows
    table = {(name, setting, "" if evaluators == "none" else evaluators): md5 for name, setting, evaluators, md5, _ in rows}
    marked = {(name, setting, "" if evaluators == "none" else evaluators) for name, setting, evaluators, _, mark in rows if mark == "published"}
    assert table == TEXTS, "prompts/README.md: the checksums of the task texts this code gives"
    assert marked == set(PUBLISHED), f"prompts/README.md marks as published: {sorted(marked)}"


def test_every_setting_has_a_task_text_that_fills_in_completely():
    for name in SETS:
        rec = datasets.load(name)[0]
        texts = {}
        for setting in datasets.info(name)["settings"]:
            for evaluators in ([], ["geometry"], ["geometry", "physics"], ["rosetta"], ["geometry", "physics", "rosetta"]):
                text = tasktext.task_text(name, setting, evaluators)
                assert "{RESOURCES}" not in text and "{EVALUATORS}" not in text
                assert ("evaluate/evaluate.py" in text) == bool(evaluators) and all(f"{n}: " in text for n in evaluators)
                filled = tasktext.fill(text, rec, 180, 2)
                assert not re.search(r"\{[A-Z_]+\}", filled), f"{name}, {setting}: a placeholder is left: {re.findall(r'{[A-Z_]+}', filled)}"
                assert rec["sequence"] in filled and f"({rec['length']} residues)" in filled and "You have 180 minutes" in filled and "You have 2 processor cores" in filled
                for u in rec["units"]:                                   # nothing of the scoring is in the text: no unit, no range, no target id
                    assert u["unit"] not in filled and rec["target"] not in filled
                texts[(setting, tuple(evaluators))] = text
            filled = tasktext.fill(tasktext.task_text(name, setting, []), rec, 180, 2)
            assert (rec["release_date"] in filled) == (setting == "open-book"), f"{name}, {setting}: the date of the PDB view belongs into the open-book text only"
            assert ("`pdb/` holds" in filled) == (setting == "open-book") and ("`seqdb/` holds" in filled) == (setting != "closed-book")
        assert len(set(texts.values())) == len(texts), f"{name}: two settings or evaluator choices have the same text"
    assert tasktext.fill("{MINUTES}", datasets.load("casp16")[0], 7.5, 2) == "7.5" and tasktext.fill("{MINUTES}", datasets.load("casp16")[0], 180.0, 2) == "180"
    try:
        tasktext.task_text("casp16", "open-notes", [])
        assert False, "a setting that does not exist must be refused"
    except SystemExit as ex:
        assert "open-notes" in str(ex)


def test_a_dataset_given_by_path():
    d = T.scratch("datasets_by_path")
    path = T.dataset(d, n=3)
    recs = datasets.load(path)
    assert [r["target"] for r in recs] == ["M1", "M2", "M3"] and not datasets.missing_references(path)
    assert all(u["reference_path"].startswith(path + os.sep) for r in recs for u in r["units"])
    info = datasets.info(path)
    assert info["settings"] == ["closed-book"] and info["seqdb"] == [] and datasets.seqdb(path) == {}
    assert datasets.classes(path) == ({"M1-D1": "easy", "M2-D1": "hard", "M2-D2": "hard", "M3-D1": "easy"}, ["easy", "hard"])
    assert tasktext.checksum(tasktext.task_text(path, "closed-book", [])) == tasktext.checksum(tasktext.task_text("casp16", "closed-book", [])), \
        "a dataset without lines of its own for a setting gets the benchmark's"
    try:
        tasktext.task_text(path, "open-book", [])
        assert False, "a dataset that says nothing about the data of a setting has no task text for it"
    except SystemExit as ex:
        assert "open-book" in str(ex)
    os.remove(os.path.join(path, "dataset.json"))                         # without a description: every setting, no sequence database, no classes
    bare = datasets.info(path)
    assert bare["name"] == "madeup" and bare["settings"] == list(datasets.SETTINGS) and bare["seqdb"] == [] and datasets.classes(path) == ({}, [])
    os.remove(recs[0]["units"][0]["reference_path"])
    assert datasets.missing_references(path) == ["M1-D1"]


if __name__ == "__main__":
    T.main(globals())
