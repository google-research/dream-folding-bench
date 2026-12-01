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
"""The replay pages of a run (replay.py).

    python -m pytest tests/test_replay.py        or        python tests/test_replay.py

A tiny run with the baseline agent (no model: a straight chain) is made and its pages are built: one page per target
and an index that names every target. Then the content of a page from a session of a made-up agent that wrote two
versions of its model and of its notes: the versions with their scores, the experimental structure of every unit and
the superposition onto it, what the agent said and did, its notes as they changed, its closing words. A target without
a model is named in the index and has no page; no path of the machine is in a page; nothing is written into the run,
also where the run did not record the score of its versions; the command line. The library that draws the structures
lies beside the pages, and with it the notices it came with: a directory of pages is passed on, and the library with it.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402


# The library of the pages as it lies beside them: the bundle, the notice file its first line names, and the licence of the
# library (vendor/3dmol). Whoever passes pages on passes a copy of the library on, and that copy must carry them.
LIBRARY = ["3Dmol-min.js", "3Dmol-min.js.LICENSE.txt", "3Dmol.js.LICENSE.txt"]


def data_of(page):
    """The data a page carries inside."""
    with open(page) as f:
        text = f.read()
    return json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', text, re.S).group(1).replace("<\\/", "</")), text


def snapshot(directory):
    """Every file of a directory tree with its size and the time it was last written."""
    out = {}
    for dp, dn, fs in os.walk(directory):
        for f in fs + dn:
            st = os.lstat(os.path.join(dp, f))
            out[os.path.relpath(os.path.join(dp, f), directory)] = (st.st_size, st.st_mtime_ns)
    return out


def test_the_pages_of_a_tiny_run_with_the_baseline_agent():
    T.needs_run()
    from dfbench import replay
    d = T.scratch("replay_tiny")
    ds = T.dataset(d)
    T.run("tiny", "baseline-extended", d, ds)
    rd, out = T.run_dir(d, "tiny"), os.path.join(d, "pages")
    before = snapshot(rd)
    where, pages = replay.build(rd, out=out)
    assert (where, pages) == (out, 6) and snapshot(rd) == before, "six session pages, and nothing written into the run"
    targets = [f"M{k}" for k in range(1, 7)]
    assert sorted(os.listdir(out)) == sorted(LIBRARY + ["index.html"] + [t + ".html" for t in targets]), sorted(os.listdir(out))
    for part in LIBRARY:                                                 # as they are in the repository, byte for byte
        with open(os.path.join(out, part), "rb") as f, open(os.path.join(T.REPO, "vendor", "3dmol", part), "rb") as g:
            assert f.read() == g.read(), part
    with open(os.path.join(out, "3Dmol-min.js"), "rb") as f:
        assert b"3Dmol-min.js.LICENSE.txt" in f.read(200), "the bundle names the notice file that lies beside it"
    with open(os.path.join(out, "index.html")) as f:
        index = f.read()
    assert all(f"<a href='{t}.html'>{t}</a>" in index for t in targets), "the index names every target and leads to its page"
    assert "tiny" in index and "baseline-extended" in index and "closed-book" in index
    units = T.units(d, "tiny")
    for t in targets:
        data, text = data_of(os.path.join(out, t + ".html"))
        mine = {u: r for u, r in units.items() if r["target"] == t}
        assert f"<title>{t} · tiny</title>" in text and 'href="index.html"' in text and '<script src="3Dmol-min.js">' in text
        assert data["units"] == sorted(mine) and sorted(data["refs"]) == sorted(mine), f"{t}: the page has the experimental structure of every evaluation unit"
        assert len(data["versions"]) == 1 and data["versions"][0]["units"] == {u: r["gdt_ts"] for u, r in mine.items()}, f"{t}: the score of the version is the run's own"
        v = data["versions"][0]
        assert v["pdb"].count("\n") == 4 * v["residues"] and all(len(v["fit"][u]) == 4 and all(len(row) == 3 for row in v["fit"][u]) for u in mine), "the backbone, and how to lay it on each unit"
        assert data["result"]["harness"] == "baseline-extended" and not data["running"]
    assert data_of(os.path.join(out, "M4.html"))[0]["versions"][0]["residues"] == 57, "the model is shown in the target's own numbering: the residue the target does not score is left out"


def test_what_a_page_tells_of_a_session():
    T.needs_run()
    from dfbench import replay
    d = T.scratch("replay_page")
    ds = T.dataset(d)
    T.run("told", T.agent(d, "plan", plan={"M1": "trace", "M2": "none", "M3": "paths"}), d, ds, only=["M1", "M2", "M3"])
    rd, out = T.run_dir(d, "told"), os.path.join(d, "pages")
    replay.build(rd, out=out)
    assert sorted(os.listdir(out)) == sorted(LIBRARY + ["M1.html", "M3.html", "index.html"]), "a session without a model has no page"
    with open(os.path.join(out, "index.html")) as f:
        index = f.read()
    assert "<tr><td>M2</td>" in index and "no model" in index and "<a href='M2.html'>" not in index, "but its target is named in the index"
    data, text = data_of(os.path.join(out, "M1.html"))
    recorded = T.read_jsonl(os.path.join(rd, "sessions", "t000.trace", "versions.jsonl"))
    assert [v["units"] for v in data["versions"]] == [v["units"] for v in recorded] and [v["minute"] for v in data["versions"]] == [v["minute"] for v in recorded]
    assert data["versions"][0]["moved"] is None and data["versions"][1]["moved"]["over_2A"] > 0 and data["versions"][1]["moved"]["where"], "how far the chain moved between two versions"
    assert data["versions"][1]["gdt"] > data["versions"][0]["gdt"], "the second version follows the reference further than the first"
    kinds = [e["k"] for e in data["events"]]
    assert kinds == ["say", "think", "tool", "result", "tool", "result"] and data["events"][2]["x"] == "ls" and data["events"][2]["n"] == "Bash", data["events"]
    assert [s["k"] for s in data["steps"]] == ["say", "cmd", "cmd"] and data["steps"][0]["x"] == "First I look at what is here."
    assert data["follow"] == "notes.md" and len(data["plans"]) == 2 and data["plans"][1]["added"] == ["- bend it later"] and data["plans"][1]["removed"] == [], "the notes as they changed"
    assert [v["plan"] for v in data["versions"]] == [0, 1], "each version of the model stands beside the notes as they were then"
    assert "<h2>Plan</h2>" in data["texts"]["notes.md"] and "<li>bend it later" in data["texts"]["notes.md"]
    assert data["closing"] == "<p>Done: model.pdb holds the second version.</p>" and data["result"]["turns"] == 4 and data["result"]["stop"] == "ended"
    assert "2 versions" in text and "stopped by itself" in text and "$0.25" in text

    # no path of this machine in a page: the session's directories are named as the session knows them
    data, text = data_of(os.path.join(out, "M3.html"))
    assert d not in text and T.REPO not in text and os.path.expanduser("~") not in text, "a page holds no path of the machine it was made on"
    assert data["steps"][0]["x"] == "I work in . and keep my own files in <private>/home." and data["events"][1]["x"] == "ls ./view" and data["events"][2]["x"] == "./view/view.py", data["events"]
    assert data["closing"] == "<p>The model is in ./model.pdb.</p>"


def test_a_run_that_did_not_record_the_scores_of_its_versions():
    T.needs_run()
    from dfbench import replay
    d = T.scratch("replay_unrecorded")
    ds = T.dataset(d)
    T.run("r", T.agent(d, "model"), d, ds, only=["M2", "M3"])
    rd = T.run_dir(d, "r")
    recorded = {s: T.read_jsonl(os.path.join(rd, "sessions", s + ".trace", "versions.jsonl")) for s in ("t001", "t002")}
    for s in ("t001", "t002"):                                           # as a session that ended without its examiner would have left it
        os.remove(os.path.join(rd, "sessions", s + ".trace", "versions.jsonl"))
        os.remove(os.path.join(rd, "sessions", s + ".trace", "models", "v001.scored"))
    before = snapshot(rd)
    out, pages = replay.build(rd, out=os.path.join(d, "pages"))
    assert pages == 2 and snapshot(rd) == before, "the scores are worked out elsewhere: nothing is written into the run"
    for s, t in (("t001", "M2"), ("t002", "M3")):
        data, _ = data_of(os.path.join(out, t + ".html"))
        assert data["versions"][0]["units"] == recorded[s][0]["units"] and data["versions"][0]["gdt"] == recorded[s][0]["gdt_ts"], f"{t}: the scores are those the run would have recorded"
    assert data["versions"][0]["pdb"].split("\n")[0][22:26].strip() == "11", "M3: the model is shown in the numbering of the target's references"


def test_the_command():
    T.needs_run()
    d = T.scratch("replay_command")
    ds = T.dataset(d)
    T.run("r", "baseline-extended", d, ds, only=["M1", "M2", "M3"])
    runs = os.path.join(d, "runs")
    r = T.dfb("replay", "r", "-o", runs, "--out", os.path.join(d, "by_name"))
    assert r.returncode == 0 and "3 session pages" in r.stdout and os.path.join(d, "by_name", "index.html") in r.stdout, r.stdout + r.stderr
    r = T.dfb("replay", os.path.join(runs, "r"), "--n", "2", cwd=d)
    assert r.returncode == 0 and "2 session pages" in r.stdout, r.stdout + r.stderr
    made = os.path.join(d, "replays", "r")                                # without --out: the replays directory of where the command is given
    assert sorted(os.listdir(made)) == sorted(LIBRARY + ["M1.html", "M2.html", "index.html"])
    with open(os.path.join(made, "index.html")) as f:
        index = f.read()
    assert "<tr><td>M3</td>" in index and "not built" in index, "a target whose page was not asked for is named all the same"
    r = T.dfb("replay", "no-such-run", "-o", runs)
    assert r.returncode != 0 and "no run at" in r.stderr and "Traceback" not in r.stderr, r.stdout + r.stderr


if __name__ == "__main__":
    T.main(globals())
