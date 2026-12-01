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
"""Datasets (target sets): what is folded, what a model is scored against, and what data a session of each setting gets.

    records = load("casp16")            # datasets/casp16/set.json
    info("casp16")                      # datasets/casp16/dataset.json: its sequence databases, settings, classes
    subset("casp16", "v0")              # a named list of target ids of that set (datasets/casp16/subsets.json)
    names()                             # the datasets there are

A dataset is a directory `datasets/<name>/` (or any directory given by path) with

  set.json       {"format": 1, "name": ..., "about": ...,
                  "targets": [{"target": id, "sequence": the chain the agent is given, "length": its length,
                               "release_date": "YYYY-MM-DD" (the agent sees the PDB as released before this date),
                               "numbering": for each residue of the sequence the number it has in the references (null = not scored),
                               "units": [{"unit": id, "ranges": [[first, last], ...] in the references' numbering,
                                          "reference": path of the experimental structure of this unit, relative to the dataset,
                                          "difficulty": the unit's class, if the dataset has classes}]}]}
  dataset.json   the sequence databases of its open-book setting (name in the session, setting of the machine that says
                 where it is), the settings it has, how its units are classed
  resources_<setting>.md   the lines of the task text that say which data a session of that setting has (tasktext.py)
  references/    one experimental structure per evaluation unit: examiner-side files that no session can read

A target has one or more evaluation units (for CASP: the official domains); each is scored separately against its own
reference. datasets/README.md says how to add a dataset.
"""
import json
import os

from . import config as C

SETTINGS = ("open-book", "closed-book", "sequence-only")
_cache = {}


def directory(name):
    return os.path.abspath(name) if os.path.isdir(name) and os.path.isfile(os.path.join(name, "set.json")) else os.path.join(C.DATASETS, name)


def names():
    return sorted(n for n in os.listdir(C.DATASETS) if os.path.isfile(os.path.join(C.DATASETS, n, "set.json"))) if os.path.isdir(C.DATASETS) else []


def load(name):
    """-> [record] of the set; the path of each unit's reference is made absolute ("reference_path")."""
    d = directory(name)
    if d not in _cache:
        try:
            with open(os.path.join(d, "set.json")) as f:
                data = json.load(f)
        except OSError:
            raise SystemExit(f"no dataset {name!r}: there are {', '.join(names()) or 'none'} (datasets/README.md)")
        for t in data["targets"]:
            for u in t["units"]:
                u["reference_path"] = os.path.join(d, u["reference"])
        _cache[d] = data["targets"]
    return _cache[d]


def info(name):
    """-> the dataset's description (dataset.json); a dataset without one has no sequence databases of its own."""
    d = directory(name)
    try:
        with open(os.path.join(d, "dataset.json")) as f:
            out = json.load(f)
    except OSError:
        out = {}
    out.setdefault("name", os.path.basename(d))
    out.setdefault("settings", list(SETTINGS))
    out.setdefault("seqdb", [])
    return out


def checksum(name):
    """The checksum of a dataset's set.json: which targets, sequences, units and ranges a run was made with (stored with every run)."""
    import hashlib
    with open(os.path.join(directory(name), "set.json"), "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def subset(name, which):
    try:
        with open(os.path.join(directory(name), "subsets.json")) as f:
            return json.load(f)[which]
    except (OSError, KeyError):
        raise SystemExit(f"the dataset {name} has no subset {which!r} (datasets/{name}/subsets.json)")


def missing_references(name):
    return [u["unit"] for t in load(name) for u in t["units"] if not os.path.isfile(u["reference_path"])]


def release_dates(name):
    return sorted({t["release_date"] for t in load(name)})


def seqdb(name):
    """-> {name in the session ("seqdb/..."): where it is on this machine} for the dataset's sequence databases."""
    return {"seqdb/" + d["name"]: C.seqdb(d["key"], d["name"]) for d in info(name)["seqdb"]}


def pdb_view(name, date):
    """Where the PDB as released before `date` is on this machine."""
    return os.path.join(C._p(info(name).get("pdb_views", "PDB_VIEWS"), C.PDB_VIEWS), date)


def classes(name):
    """-> ({unit: class}, [classes in order]) of a dataset whose units are classed; ({}, []) otherwise."""
    c = info(name).get("classes") or {}
    field = c.get("field")
    if not field:
        return {}, []
    by = {u["unit"]: u.get(field) for t in load(name) for u in t["units"] if u.get(field) is not None}
    return by, [x for x in c.get("order", []) if x in set(by.values())] or sorted(set(by.values()))
