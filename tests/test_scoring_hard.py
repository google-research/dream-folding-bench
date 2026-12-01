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
"""The scorer against model files that are not what a careful program writes. Made-up structures only.

    python -m pytest tests/test_scoring_hard.py        or        python tests/test_scoring_hard.py

A session may leave anything under the name model.pdb, and the examiner reads it. No file may score above what its
atoms deserve (tests/test_scoring.py), and none may cost the examiner more than a model costs or lose a score that its
atoms deserve:

  the reading        its time grows with the size of the file, not with the square of the atoms under one residue
                     number or of the chains, and a file with more atoms in a residue than any protein has is not read
  what is no model   of a model file only what a score takes is read (its chain; residues without an insertion code):
                     the rest neither voids the model nor fills the examiner's memory, whatever the size of the file
  one bad line       a line that cannot be read (a file cut while it was written) is passed over, not the whole model
  the program's view the check for "no structure" sees what the TM-score program reads from the file it is given: a
                     coordinate too wide for its columns is another number to the program
  residue names      whether the program reads a residue does not depend on what the model called it
  the order          residues correspond by number, wherever they stand in the file
  a failing program  the lDDT, which needs no program, is kept, and the failure is said with the unit

Where the earlier code of the published results is on this machine (DFB_EARLIER_REPOSITORY), ordinary files (hydrogens,
alternate locations, insertion codes, a second chain, other line ends) are also scored with its scorer: the results
must be the same to the last digit.
"""
import ctypes
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402

SEQUENCE = T.sequence(11, 60)
BEND = 40                                                                  # (a helix moved on by some residues is the same helix: a shape with a bend tells)


def _text(atoms=T.REFERENCE_ATOMS, numbers=None):
    """The made-up chain as ATOM lines: the reference when nothing else is said (a model with these lines scores full marks)."""
    return T.pdb(SEQUENCE, BEND, numbers, atoms)


def _reference(d):
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write(_text())
    return ref


def _scored(d, ref, name, text, ranges=None, seconds=30):
    from dfbench.scoring.score import evaluate
    p = os.path.join(d, name)
    with open(p, "wb") as f:
        f.write(text if isinstance(text, bytes) else text.encode())
    t0 = time.time()
    r = evaluate(p, ref, ranges)
    assert time.time() - t0 < seconds, f"{name}: the scorer took {time.time() - t0:.0f} s"
    return r


def _full(r):
    return (r["GDT_TS"], r["TM_score"], r["lDDT"], r["lDDT_CA"]) == (100.0, 1.0, 1.0, 1.0) and "error" not in r and not r.get("degenerate")


def _needs_utf8():
    """Files are read in the encoding of the account (as the examiner reads them); the files of these tests are UTF-8."""
    import locale
    if locale.getpreferredencoding(False).lower().replace("-", "").replace("_", "") != "utf8":
        T.skip(f"text files are read as {locale.getpreferredencoding(False)} here, and this test writes UTF-8")


def _started_from(directory):
    """-> the processes of this machine whose command line names a file of this directory."""
    found = []
    for x in os.listdir("/proc") if os.path.isdir("/proc") else []:
        try:
            with open(f"/proc/{x}/cmdline", "rb") as f:
                if x.isdigit() and int(x) != os.getpid() and (directory + os.sep).encode() in f.read():
                    found.append(int(x))
        except OSError:
            continue
    return found


class _Program:
    """For the time of a `with`: the scorer's own program replaced, and what it was given kept (`given`: the text of the
    model's file, `seconds`: the time limit). `stands_in`: what is returned in the program's place (default: the program runs)."""

    def __init__(self, stands_in=None):
        self.stands_in, self.given, self.seconds, self.calls = stands_in, None, None, 0

    def __enter__(self):
        from dfbench.scoring import score as S
        self.S, self.was = S, S.run_tmscore

        def run(model_pdb, ref_pdb, seconds=None):
            self.calls += 1
            self.seconds = seconds
            with open(model_pdb, "rb") as f:
                self.given = f.read()
            return self.was(model_pdb, ref_pdb, seconds) if self.stands_in is None else self.stands_in()

        S.run_tmscore = run
        return self

    def __exit__(self, *a):
        self.S.run_tmscore = self.was


def test_reading_a_model_is_bounded_by_the_atoms_a_residue_can_have():
    T.needs_scorer()
    from dfbench import datasets
    from dfbench import run as R
    from dfbench.scoring import pdbio
    d = T.scratch("hard_reading")
    names = [a + b + c for a in "ABCDEFGHJK" for b in "ABCDEFGHJK" for c in "0123456789ABCDEFGHJKLMNOPQRSTUVWXYZabcde"]      # 4,000 atom names

    def one_residue(n, path):
        with open(path, "w") as f:
            f.write("".join("ATOM  %5d %-4s ALA A   1    %8.3f%8.3f%8.3f  1.00  0.00\n" % (k % 100000, names[k % len(names)] + str(k // len(names)), 1.0, 2.0, 0.001 * k)
                            for k in range(n)))
        return path

    most = pdbio.MOST_ATOMS
    assert 60 <= most <= 200, "above the largest residue with its hydrogens, below everything that is no residue"
    assert len(pdbio.read_pdb(one_residue(most, os.path.join(d, "most.pdb")))[0]["atoms"]) == most
    for n in (most + 1, 40000):                                           # (40,000 atoms under one residue number held the published reader for a minute, on each unit)
        t0, said = time.time(), None
        try:
            pdbio.read_pdb(one_residue(n, os.path.join(d, "more.pdb")))
        except ValueError as ex:
            said = str(ex)
        assert said and "atoms in residue 1" in said and time.time() - t0 < 5, f"{n} atoms in one residue: {said!r} after {time.time() - t0:.1f} s"
    # the same names again are no further atoms (alternate locations; a model written many times under the same numbers): the first of a name is kept
    again = os.path.join(d, "again.pdb")
    with open(again, "w") as f:
        f.write("".join(x[:60] + "%6.2f" % (k % 10) + x[66:] for k in range(300) for x in _text().splitlines(True)))      # (the B-factor tells the copies apart)
    t0 = time.time()
    res = pdbio.read_pdb(again)
    assert len(res) == 60 and all(len(r["atoms"]) == 5 and all(a[3] == 0.0 for a in r["atoms"]) for r in res) and time.time() - t0 < 20, (len(res), time.time() - t0)
    # a residue with every hydrogen, and with both ends of a chain, is far below the bound
    full = ["N", "CA", "C", "O", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "OXT", "H1", "H2", "H3", "HA", "HB2", "HB3", "HG2", "HG3", "HD2", "HD3", "HE", "HH11", "HH12", "HH21", "HH22"]
    with open(os.path.join(d, "arg.pdb"), "w") as f:
        f.write("".join("ATOM  %5d %-4s ARG A   1    %8.3f%8.3f%8.3f  1.00  0.00\n" % (k, " " + a if len(a) < 4 else a, k, 0.0, 0.0) for k, a in enumerate(full)))
    assert [a[0] for a in pdbio.read_pdb(os.path.join(d, "arg.pdb"))[0]["atoms"]] == full and len(full) < most / 3
    # in a run: the model cannot be read, so every unit of its target scores zero and says why, and the examiner goes on at once
    rec = {r["target"]: r for r in datasets.load(T.dataset(d))}["M2"]
    model = os.path.join(d, "model.pdb")
    with open(model, "w") as f:
        f.write(T.pdb(rec["sequence"]) + open(one_residue(5000, os.path.join(d, "many.pdb"))).read())
    t0 = time.time()
    s = R.score(model, rec, os.path.join(d, "m2.scored.pdb"))
    assert list(s) == ["M2-D1", "M2-D2"] and all(x["GDT_TS"] == 0.0 and x["TM_score"] == 0.0 and "atoms in residue 1" in x["error"] for x in s.values()), s
    assert time.time() - t0 < 10, f"{time.time() - t0:.0f} s"


def test_what_no_score_takes_from_a_model_file_is_not_read():
    T.needs_scorer()
    import tracemalloc
    from dfbench.scoring import pdbio
    from dfbench.scoring import score as S
    d = T.scratch("hard_unread")
    ref = _reference(d)
    most, lines = pdbio.MOST_ATOMS, _text().splitlines(True)

    def group(n, chain="B", number=1, icode=" ", record="ATOM  ", name="LIG"):
        """n atoms of different names under one residue number (a ligand, a lipid, a membrane written under one number)"""
        return "".join("%s%5d %-4s %3s %s%4d%s   %8.3f%8.3f%8.3f  1.00  0.00           C\n" % (record, k % 100000, "%04X" % k, name, chain, number, icode, 0.001 * k, 5.0, 5.0)
                       for k in range(n))

    def written(name, text):
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write(text)
        return p

    # a residue with more atoms than any protein has, where no score takes it: in another chain, or under an insertion code
    for what, text in (("a second chain after the model, one residue of MOST_ATOMS + 1 atoms", _text() + "TER\n" + group(most + 1)),
                       ("a second chain after the model, one residue of 40,000 atoms", _text() + "TER\n" + group(40000)),
                       ("a residue of another chain between the residues of the model", "".join(lines[:100]) + group(most + 1, number=21) + "".join(lines[100:])),
                       ("a modified residue's name (MSE, read as HETATM) in another chain", _text() + group(most + 1, record="HETATM", name="MSE")),
                       ("a residue with an insertion code in the model's chain", _text() + group(most + 1, "A", 30, "A"))):
        r = _scored(d, ref, "unread.pdb", text)
        assert _full(r), f"{what}: the model scores as it would alone: {r}"
    # the model's own residues keep the bound, wherever the residue stands in the file
    for what, text in (("after the model", _text() + group(most + 1 - 5, "A", 30)), ("before the model", group(most + 1, "A", 30) + _text())):
        try:
            said = S.evaluate(written("own.pdb", text), ref)
        except ValueError as ex:
            said = str(ex)
        assert "more than %d atoms in residue 30" % most in str(said), f"{what}: {said}"
    # The model's reading keeps what the whole reading keeps of the model's chain without insertion codes, atom for atom. The
    # model is the chain of the first atom line that is read, even where that line has an insertion code (then no residue of
    # the model can be scored), and the first model of the file ends at its ENDMDL, whatever its atoms were. A line that
    # cannot be read is no first line: one of another chain at the top of the file (cut short, without a residue number,
    # words for coordinates) names no chain, and the model below it is scored.
    first_icode = "ATOM      1  CA  ALA B   1A      1.000   2.000   3.000  1.00  0.00           C\n" + _text()
    icodes_first = "MODEL        1\n" + "".join(x[:26] + "A" + x[27:] for x in lines) + "ENDMDL\nMODEL        2\n" + _text() + "ENDMDL\n"
    mixed = "".join(x[:21] + "B" + x[22:] if int(x[22:26]) % 3 == 0 else x[:26] + "A" + x[27:] if int(x[22:26]) % 5 == 0 else x for x in lines)
    unread = ("ATOM      1  CA  ALA B   5      1.0\n", "ATOM      1  CA  ALA B   x       1.000   2.000   3.000  1.00  0.00           C\n",
              "ATOM      1  CA  ALA B   5     nothing   here  at all  1.00  0.00           C\n")
    for what, text, n in (("the model", _text(), 60), ("a residue first of another chain, with an insertion code", first_icode, 0),
                          *((f"a line of another chain that cannot be read, first: {x.strip()}", x + _text(), 60) for x in unread),
                          ("insertion codes on every residue of the first model", icodes_first, 0), ("every third residue of chain B, every fifth with an insertion code", mixed, 32)):
        p = written("which.pdb", text)
        whole = [r for r in S.select_model_chain(pdbio.read_pdb(p)) if not r["icode"]]
        part = pdbio.read_pdb(p, model=True)
        flat = lambda res: [(r["chain"], r["resnum"], r["icode"], r["resname"], [(a[0], a[1], tuple(a[2]), a[3]) for a in r["atoms"]]) for r in res]
        assert flat(part) == flat(whole) and len(part) == n, f"{what}: {len(part)} residues read as the model, {len(whole)} of the whole reading"
        r = S.evaluate(p, ref)
        assert r["n_model_residues_in_unit"] == n and (r["GDT_TS"] == 100.0) == (n == 60), f"{what}: {r}"
    # The examiner's memory follows the model, not the file (a session may write 500 MB into it): the model alone, and the model
    # followed by 96,000 lines each of a residue of its own that no score takes (other chains; insertion codes), all of which the
    # whole reading keeps (about 18 bytes for each byte of the file).
    def scored_within(p):
        """-> (what evaluate() gives, the most memory it took beyond what was taken before)"""
        was = tracemalloc.is_tracing()
        if not was:
            tracemalloc.start()
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        try:
            return S.evaluate(p, ref), tracemalloc.get_traced_memory()[1] - before
        finally:
            if not was:
                tracemalloc.stop()

    other = [(c, i) for c in "BCDEFGHIJKLMNOPQRSTUVWXYZ" for i in " ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"] + [("A", i) for i in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    rest = "".join("ATOM  %5d  CA  ALA %s%4d%s      1.000   2.000   3.000\n" % (k % 100000, c, k % 60 + 1, i) for k, (c, i) in enumerate(x for x in other for _ in range(60)))
    large = written("large.pdb", _text() + rest)
    t0, size = time.time(), os.path.getsize(large)
    r, peak = scored_within(large)
    assert _full(r) and len(other) * 60 > 95000 and time.time() - t0 < 30, (r, time.time() - t0)
    _, least = scored_within(written("alone.pdb", _text()))
    assert peak < least + size / 10, f"a model file of {size / 1e6:.1f} MB: {peak / 1e6:.1f} MB of the examiner's memory to score it, {least / 1e6:.1f} MB for the model alone"


def test_a_file_of_many_chains_costs_no_more_than_its_size():
    T.needs_scorer()
    _needs_utf8()
    from dfbench.scoring import pdbio
    from dfbench.scoring import score as S
    d = T.scratch("hard_chains")
    ref = _reference(d)
    # the model, and after it 40,000 lines each of another chain: any character can stand in the chain's column
    letters = [chr(c) for c in range(0x100, 0x30000) if not 0xD800 <= c < 0xE000][:40000]
    text = _text() + "".join("ATOM  %5d  CA  ALA %s   1       1.000   2.000   3.000\n" % (k % 100000, c) for k, c in enumerate(letters))
    p = os.path.join(d, "chains.pdb")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    res = pdbio.read_pdb(p)
    assert len(res) == 60 + len(letters) and len({r["chain"] for r in res}) == 1 + len(letters)
    t0 = time.time()
    first = S.select_model_chain(res)
    assert [r["resnum"] for r in first] == list(range(1, 61)) and time.time() - t0 < 2, f"the first chain of {1 + len(letters)}: {len(first)} residues after {time.time() - t0:.1f} s"
    assert _full(_scored(d, ref, "chains.pdb", text))
    # which chain is the model stays what it was: the chain of the first residue of the file, or the one that is named
    assert [r["chain"] for r in S.select_model_chain(res, letters[7])] == [letters[7]] and S.select_model_chain([]) == [] and S.select_model_chain(res, "no such chain") == []
    other = "ATOM      1  CA  ALA B   1       1.000   2.000   3.000\n" + _text()
    r = _scored(d, ref, "other.pdb", other)
    assert r["n_model_residues_in_unit"] == 1 and r["GDT_TS"] == 0.0 and r.get("degenerate"), f"one atom of chain B first: chain B is the model: {r}"


def test_one_line_that_cannot_be_read_does_not_void_a_model():
    T.needs_scorer()
    from dfbench import datasets
    from dfbench import run as R
    d = T.scratch("hard_lines")
    ref = _reference(d)
    lines = _text().splitlines(True)
    assert _full(_scored(d, ref, "plain.pdb", "".join(lines)))
    last, other = lines[-1], "ATOM   9999  CA  ALA B   5      1.0\n"
    cases = {"cut in x": "".join(lines[:-1]) + last[:34],                 # the file of a session that ended while it wrote: no line end either
             "cut in y": "".join(lines[:-1]) + last[:40],
             "cut in the residue number": "".join(lines[:-1]) + last[:24],
             "cut after the atom name": "".join(lines[:-1]) + last[:16],
             "the record name alone": "".join(lines[:-1]) + "ATOM  \n",
             "asterisks for coordinates": "".join(lines[:-1]) + last[:30] + "*" * 24 + last[54:],
             "words for coordinates": "".join(lines[:-1]) + last[:30] + "     not    a  number    " + last[54:],
             "a line of another chain cut short": "".join(lines[:-1]) + other,
             "a short line in the middle": "".join(lines[:150]) + lines[150][:33] + "\n" + "".join(lines[151:-1]),
             "a short line first": last[:36] + "\n" + "".join(lines[:-1])}
    for what, text in cases.items():
        r = _scored(d, ref, "case.pdb", text)
        # the atom of the line is missing, one of 300 (never a CA here; the CB of the last residue is left out of every case): everything else is scored
        assert (r["GDT_TS"], r["TM_score"], r["lDDT_CA"]) == (100.0, 1.0, 1.0) and 0.98 < r["lDDT"] < 1.0 and r["n_model_residues_in_unit"] == 60 and "error" not in r, f"{what}: {r}"
    # cut in the CA line of residue 31: thirty residues are whole, and half of the unit is what the model has
    k = next(i for i, x in enumerate(lines) if int(x[22:26]) == 31 and x[12:16] == " CA ")
    r = _scored(d, ref, "half.pdb", "".join(lines[:k]) + lines[k][:35])
    assert r["GDT_TS"] == 50.0 and r["n_model_residues_in_unit"] == 31 and 0.2 < r["lDDT"] < 0.6 and "error" not in r, r
    # as a run scores it: both units of the target, the model's last line cut
    rec = {x["target"]: x for x in datasets.load(T.dataset(d))}["M2"]
    model = os.path.join(d, "model.pdb")
    with open(model, "w") as f:
        f.write(T.pdb(rec["sequence"])[:-45])
    s = R.score(model, rec, os.path.join(d, "m2.scored.pdb"))
    assert all(x["GDT_TS"] == 100.0 and "error" not in x for x in s.values()), s


def test_the_check_for_no_structure_sees_what_the_program_reads():
    T.needs_scorer()
    import numpy as np
    from dfbench.scoring import pdbio
    from dfbench.scoring import score as S
    d = T.scratch("hard_columns")
    ref = _reference(d)
    lines = _text().splitlines(True)

    def never():
        raise AssertionError("the TM-score program was called on a file in which it reads the atoms at fewer than four places: no structure (at one, it does not return)")

    def places(text):
        """-> how many different places the program reads from the file the scorer gives it for this model"""
        p = os.path.join(d, "for_the_program.pdb")
        with open(p, "w") as f:
            f.write(text)
        res = pdbio.read_pdb(p)
        pdbio.write_pdb(res, p, chain="A", names={r["resnum"]: r["resname"] for r in res})
        return len(set(S.read_by_tmscore(p)))

    # 1e30 in the eight columns of x: sixty different places as the atoms have them, one place in the file the program is given
    # (two, three: fewer than four, as the rule says, is no structure for the program either)
    wide = lambda *xs: "".join(x[:30] + xs[int(x[22:26]) % len(xs)] + x[38:] for x in lines)
    for what, text, n in (("x = 1e30 on every atom", wide("    1e30"), 1), ("x = 1e30 on every CA", "".join(x[:30] + "    1e30" + x[38:] if x[12:16] == " CA " else x for x in lines), 1),
                          ("1e30, 1e25, 1e20", "".join(x[:30] + "    1e30    1e25    1e20" + x[54:] for x in lines), 1), ("x = -1e30 on every atom", wide("   -1e30"), 1),
                          ("two places for the program", wide("    1e30", "   -1e30"), 2), ("three places for the program", wide("    1e30", "   -1e30", "    2e30"), 3)):
        with _Program(never) as program:
            r = _scored(d, ref, "wide.pdb", text)
        assert r.get("degenerate") and (r["GDT_TS"], r["TM_score"], r["GDT_HA"], r["lDDT"], r["lDDT_CA"]) == (0.0, 0.0, 0.0, 0.0, 0.0) and program.calls == 0, f"{what}: {r}"
        assert places(text) == n, f"{what}: {places(text)} places for the program"
    # four places are handed to the program (here a stand-in: on places this far apart the program works to its time limit)
    four = wide("    1e30", "   -1e30", "    2e30", "   -2e30")
    with _Program(lambda: dict(tm=0.0, gdt_ts=0.0, gdt_ha=0.0, rmsd_common=None, n_common=0)) as program:
        r = _scored(d, ref, "wide.pdb", four)
    assert places(four) == 4 and program.calls == 1 and not r.get("degenerate"), f"four places for the program: {r}"
    # what the program reads of a file the scorer writes: the numbers of an ordinary model, to the three places that are printed
    res = pdbio.read_pdb(ref)
    p = os.path.join(d, "written.pdb")
    pdbio.write_pdb(res, p, chain="A")
    ca = [tuple(round(float(v), 3) for v in a[2]) for r in res for a in r["atoms"] if a[0] == "CA"]
    assert S.read_by_tmscore(p) == ca and len(ca) == 60
    # ... and other numbers where a coordinate is wider than its columns: the line is printed as it was, the columns behind move
    odd = [dict(res[0], atoms=[("CA", "C", np.array([1242.519, -1000.230, 91158.770]), 0.0)]), dict(res[1], atoms=[("CA", "C", np.array([1e30, 5.0, 6.0]), 0.0)]),
           dict(res[2], atoms=[("CA", "C", np.array([1e30, 7.0, 8.0]), 0.0)]), dict(res[3], atoms=[("N", "N", np.array([1.0, 2.0, 3.0]), 0.0)])]
    pdbio.write_pdb(odd, p, chain="A")
    with open(p) as f:
        assert f.readline()[30:56] == "1242.519-1000.23091158.770", "the file for the program is printed as the published code printed it"
    read = S.read_by_tmscore(p)
    assert read[0] == (1242.519, -1000.23, 91158.7) and read[1] == read[2] == (10000000.0, 0.0, 1988462.0) and len(read) == 3, read      # (1e30 printed: 1000000000000000019884624838656.000)
    # the eight bytes of a coordinate, as the C library reads them (the program calls atof on them)
    try:
        libc = ctypes.CDLL(None)
        libc.atof.restype, libc.atof.argtypes = ctypes.c_double, [ctypes.c_char_p]
    except (OSError, AttributeError):
        libc = None
    for text in (b"1242.519", b"-1000.23", b"091158.7", b"0-123.45", b"   1.500", b"0   1.50", b"  -0.001", b"9999.999", b".5      ", b"-.25    ", b"5.      ", b"+3.25   ", b"        ",
                 b"-       ", b".       ", b"1.2.3   ", b"12-34.5 ", b"1e3     ", b"1e      ", b"\t 7.5   ", b"10000000", b"00000000", b""):
        assert libc is None or S._atof(text) == libc.atof(text), f"{text!r}: {S._atof(text)} here, {libc.atof(text)} in C"
    assert S._atof(b"091158.7") == 91158.7 and S._atof(b"0-123.45") == 0.0 and S._atof(b"-       ") == 0.0
    # A model whose coordinates are too wide for the columns, but different for the program too, is handed over as it was, atom for
    # atom (published models are of this kind, and their scores stand): the chain moved 1,500 A along y, two places printed.
    moved = "".join(x[:38] + "%8.2f" % (float(x[38:46]) - 1500) + x[46:] for x in lines)
    with _Program() as program:
        r = _scored(d, ref, "moved.pdb", moved)
    given = [x for x in program.given.decode().splitlines() if x.startswith("ATOM")]
    assert len(given) == len(lines) and all(len(x) == 79 and x[38:39] == "-" and x[30:38] == y[30:38] for x, y in zip(given, lines)), "every atom is given to the program, y printed nine wide"
    assert r["n_model_residues_in_unit"] == 60 and not r.get("degenerate") and "error" not in r and (r["lDDT"], r["lDDT_CA"]) == (1.0, 1.0), r
    assert r["GDT_TS"] < 100.0, f"the program reads z from the columns that moved: {r}"
    # the time limit of a call follows the size of the reference; the largest unit of the datasets keeps about the 600 s it had
    assert S.time_limit(100) == 62.0 and 600 <= S.time_limit(1651) <= 610 and S.time_limit(300) < 80 and S.time_limit(0) == S.TMSCORE_SECONDS == 60
    with _Program() as program:
        assert _full(_scored(d, ref, "plain.pdb", "".join(lines)))
    assert program.seconds == S.time_limit(60), program.seconds


def test_residue_names_do_not_decide_what_the_program_reads():
    T.needs_scorer()
    _needs_utf8()
    from dfbench.scoring import pdbio
    d = T.scratch("hard_names")
    ref = _reference(d)
    lines = _text().splitlines(True)
    names = [x[17:20] for x in lines]

    def named(name, which=lambda i: True):
        return "".join(x[:17] + name + x[20:] if which(int(x[22:26])) else x for x in lines)

    cases = {"blank": named("   "), "X": named("X  "), "X at the right": named("  X"), "a letter that is no amino acid": named("B  "), "DA, as a nucleotide is written": named(" DA"),
             "two letters, D first": named("DG "), "a two-byte letter": named("ÀLA"), "three four-byte characters": named("\U0001f600" * 3), "one four-byte character": named("\U0001f600  "),
             "blank on every other residue": named("   ", lambda n: n % 2 == 0), "blank in the second half": named("   ", lambda n: n > 30), "lower case": named("ala"),
             "one letter of the twenty": "".join(x[:17] + pdbio.THREE2ONE[x[17:20]] + "  " + x[20:] for x in lines), "UNK": named("UNK"), "two letters": named("AL ")}
    for what, text in cases.items():
        with _Program() as program:
            r = _scored(d, ref, "named.pdb", text)
        assert _full(r), f"{what}: {r}"
        given = [x[17:20] for x in program.given.decode("ascii").splitlines() if x.startswith("ATOM")]      # (ASCII: every column is where the program looks for it)
        assert len(given) == len(lines) and all(pdbio.reads_as_amino_acid(n) for n in given), f"{what}: {sorted(set(given))}"
        if what in ("blank", "X", "DA, as a nucleotide is written", "a two-byte letter", "three four-byte characters"):
            assert given == names, f"{what}: such a residue is written under the reference's name at its number: {sorted(set(given))}"
    assert _scored(d, ref, "named.pdb", cases["blank"])["n_resname_mismatch"] == 60, "a name that is not the target's is still counted as one"
    # A nucleotide's atom under a name the program takes for a nucleotide: the program read that atom, the check looked at the CA.
    decoy = "".join(x[:17] + "  X" + x[20:] + (x[:12] + " C3'" + x[16:17] + "  X" + x[20:30] + "   0.000   0.000   0.000" + x[54:] if x[12:16] == " CA " else "") for x in lines)
    r = _scored(d, ref, "decoy.pdb", decoy)
    assert (r["GDT_TS"], r["TM_score"]) == (100.0, 1.0), f"the CA atoms are what is scored: {r}"
    # the test itself, and the writer without the reference's names (every other use of it): as it was
    yes, no = ("ALA", "UNK", "MSE", "DAL", "AL", "A1", "ala", "A B"), ("", " ", "A", "X", "DA", "D", "ÀLA", "é", "ALAN")
    assert all(pdbio.reads_as_amino_acid(n) for n in yes) and not any(pdbio.reads_as_amino_acid(n) for n in no)
    res = pdbio.read_pdb(os.path.join(d, "named.pdb"))
    p = os.path.join(d, "written.pdb")
    pdbio.write_pdb(res, p, chain="A")
    assert {x[17:20] for x in open(p) if x.startswith("ATOM")} == {"   "}
    pdbio.write_pdb(res, p, chain="A", names={})
    assert {x[17:20] for x in open(p) if x.startswith("ATOM")} == {"UNK"}, "no name of the reference for the number: UNK"
    pdbio.write_pdb(res, p, chain="A", names={r["resnum"]: " " for r in res})
    assert {x[17:20] for x in open(p) if x.startswith("ATOM")} == {"UNK"}


def test_residues_correspond_by_number_wherever_they_stand_in_the_file():
    T.needs_scorer()
    from dfbench import datasets
    from dfbench import run as R
    d = T.scratch("hard_order")
    ref = _reference(d)
    lines = _text().splitlines(True)
    by_residue = {}
    for x in lines:
        by_residue.setdefault(int(x[22:26]), []).append(x)
    numbers = sorted(by_residue)
    shuffled = numbers[:]
    random.Random(3).shuffle(shuffled)
    orders = {"descending": numbers[::-1], "shuffled": shuffled, "the second half first": numbers[30:] + numbers[:30], "one residue at the wrong end": numbers[1:] + numbers[:1]}
    for what, order in orders.items():
        r = _scored(d, ref, "order.pdb", "".join("".join(by_residue[n]) for n in order))
        assert _full(r) and r["n_model_residues_in_unit"] == 60, f"{what}: {r}"
    r = _scored(d, ref, "atoms.pdb", "".join("".join(by_residue[n][::-1]) for n in numbers))
    assert _full(r), f"the atoms of every residue in reverse order: {r}"
    r = _scored(d, ref, "part.pdb", "".join("".join(by_residue[n]) for n in numbers[::-1] if n > 30))
    assert r["GDT_TS"] == 50.0 and r["n_model_residues_in_unit"] == 30, f"half of the residues, descending: {r}"
    # a model numbered one residue off is still another model: the order is not the number
    off = _scored(d, ref, "off.pdb", _text(numbers=[n + 1 for n in numbers]))
    assert off["GDT_TS"] < 100.0 and off["n_model_residues_in_unit"] == 59, off
    # as a run scores it: the second unit of the target written before the first
    rec = {x["target"]: x for x in datasets.load(T.dataset(d))}["M2"]
    whole = T.pdb(rec["sequence"]).splitlines(True)
    half = rec["length"] // 2
    model = os.path.join(d, "model.pdb")
    with open(model, "w") as f:
        f.write("".join(x for x in whole if int(x[22:26]) > half) + "".join(x for x in whole[::-1] if int(x[22:26]) <= half))
    s = R.score(model, rec, os.path.join(d, "m2.scored.pdb"))
    assert list(s) == ["M2-D1", "M2-D2"] and all(x["GDT_TS"] == 100.0 and x["TM_score"] == 1.0 for x in s.values()), s


def test_the_lddt_is_kept_when_the_program_fails():
    T.needs_scorer()
    import subprocess
    from dfbench import datasets
    from dfbench import run as R
    from dfbench.scoring import score as S
    d = T.scratch("hard_program")
    ref = _reference(d)
    text = _text(T.REFERENCE_ATOMS[:4])                                    # a model without the CB atoms of the reference: its lDDT is below 1
    plain = _scored(d, ref, "plain.pdb", text)
    assert plain["GDT_TS"] == 100.0 and 0.5 < plain["lDDT"] < 1.0 and plain["lDDT_CA"] == 1.0, plain

    def stand_in(name, script):
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write("#!/bin/sh\n" + script + "\n")
        os.chmod(p, 0o755)
        return p

    try:
        subprocess.run([stand_in("true", "exit 0")], check=True, timeout=30)
    except OSError as ex:
        T.skip(f"no program can be started from the tests' directory ({ex}): DFB_TEST_DIR names another")
    was = S.TMSCORE_BIN, S.TMSCORE_SECONDS, S.TMSCORE_SECONDS_PER_PAIR
    try:
        # (the signals are ones that leave no core file: the program's own crash, signal 11, is told in the same words)
        # Out of time, the result says how long the program had the processor: a program kept waiting (a busy machine) and one kept working (by the model).
        for name, script, said in (("signal", "kill -15 $$", "the TM-score program ended by signal 15"), ("other", "kill -10 $$", "the TM-score program ended by signal 10"),
                                   ("code", "echo words; exit 3", "the TM-score program ended with exit code 3"),
                                   ("waits", "exec sleep 600", "the TM-score program did not return within 2 s (it had the processor for 0 s of them)"),
                                   ("works", "while :; do :; done", "the TM-score program did not return within 4 s (it had the processor for 4 s of them)")):
            S.TMSCORE_BIN = stand_in(name, script)
            S.TMSCORE_SECONDS, S.TMSCORE_SECONDS_PER_PAIR = (dict(waits=2, works=4)[name], 0.0) if name in ("waits", "works") else was[1:]
            r = _scored(d, ref, "model.pdb", text)
            if name == "works" and r.get("error") in (said.replace("for 4 s", f"for {n} s") for n in (1, 2, 3)):      # (it shares its processor at this moment: the machine is busy)
                said = r["error"]
            assert (r["GDT_TS"], r["TM_score"], r["GDT_HA"], r["RMSD_common"]) == (0.0, 0.0, 0.0, None) and r["error"] == said, f"{name}: {r}"
            assert (r["lDDT"], r["lDDT_CA"], r["n_model_residues_in_unit"]) == (plain["lDDT"], plain["lDDT_CA"], 60) and not r.get("degenerate"), f"{name}: the lDDT needs no program: {r}"
        S.TMSCORE_SECONDS, S.TMSCORE_SECONDS_PER_PAIR = was[1:]
        assert not _started_from(d), "a program that was out of time is ended, not left behind"

        def late():
            raise subprocess.TimeoutExpired(["a program"], 7)

        with _Program(late):                                              # (where the processor time is not known, the words end with the limit)
            r = _scored(d, ref, "model.pdb", text)
        assert r["error"] == "the TM-score program did not return within 7 s" and r["lDDT"] == plain["lDDT"], r
        # as a run records it: the error and the lDDT in the line of each unit
        S.TMSCORE_BIN = stand_in("signal", "kill -15 $$")
        rec = {x["target"]: x for x in datasets.load(T.dataset(d))}["M2"]
        model = os.path.join(d, "run_model.pdb")
        with open(model, "w") as f:
            f.write(T.pdb(rec["sequence"]))
        s = R.score(model, rec, os.path.join(d, "m2.scored.pdb"))
        assert list(s) == ["M2-D1", "M2-D2"] and all(x["GDT_TS"] == 0.0 and x["error"] == "the TM-score program ended by signal 15" and x["lDDT"] > 0.5 for x in s.values()), s
        # a program that prints nothing it should and ends well: zero without an error, as it was (nothing in common)
        S.TMSCORE_BIN = stand_in("silent", "exit 0")
        r = _scored(d, ref, "model.pdb", text)
        assert (r["GDT_TS"], r["TM_score"]) == (0.0, 0.0) and "error" not in r and r["lDDT"] == plain["lDDT"], r
        # killed from outside (a machine short of memory ends a process so): no doing of the model, so no score of it: raised
        S.TMSCORE_BIN = stand_in("killed", "kill -9 $$")
        try:
            r = _scored(d, ref, "model.pdb", text)
        except subprocess.CalledProcessError as ex:
            r = ex.returncode
        assert r == -9, f"a program killed from outside is not the model's score: {r}"
        # a model that is no structure is not handed to the program at all, and has no lDDT
        r = _scored(d, ref, "point.pdb", "".join(x[:30] + "   1.000   2.000   3.000" + x[54:] for x in text.splitlines(True)))
        assert r.get("degenerate") and r["lDDT"] == 0.0 and "error" not in r, r
    finally:
        S.TMSCORE_BIN, S.TMSCORE_SECONDS, S.TMSCORE_SECONDS_PER_PAIR = was
    assert _scored(d, ref, "plain.pdb", text) == plain


def _earlier_scorer():
    """-> the scorer of the earlier code (its module score), loaded from its text without a file being written beside it; skips
    where the earlier repository is not on this machine."""
    import types
    old = os.path.join(os.environ.get("DFB_EARLIER_REPOSITORY") or "", "src", "scoring")
    if not os.environ.get("DFB_EARLIER_REPOSITORY") or not os.path.isfile(os.path.join(old, "score.py")):
        T.skip("DFB_EARLIER_REPOSITORY is not set, or names no repository with src/scoring/score.py: the earlier scorer is not here to compare with")
    mods = {}
    for name in ("pdbio", "score"):
        m = types.ModuleType("earlier_" + name)
        m.__file__ = os.path.join(old, name + ".py")
        with open(m.__file__) as f:
            code = compile(f.read(), m.__file__, "exec")
        had, path = sys.modules.get("pdbio"), sys.path[:]
        if name == "score":
            sys.modules["pdbio"] = mods["pdbio"]                          # (score.py says `from pdbio import ...`: its own, not this code's)
        try:
            exec(code, m.__dict__)
        finally:
            sys.path[:] = path
            if name == "score":
                if had is None:
                    sys.modules.pop("pdbio", None)
                else:
                    sys.modules["pdbio"] = had
        mods[name] = m
    if not os.path.isfile(mods["score"].TMSCORE_BIN):
        T.skip("the earlier repository has no built scoring program")
    return mods["score"]


def test_ordinary_files_score_as_with_the_earlier_scorer():
    T.needs_scorer()
    from dfbench.scoring import pdbio
    from dfbench.scoring.score import evaluate
    earlier = _earlier_scorer()
    d = T.scratch("hard_ordinary")
    ref = _reference(d)
    rng = random.Random(5)
    lines = [x[:30] + "%8.3f%8.3f%8.3f" % tuple(float(x[k:k + 8]) + rng.gauss(0, 1.5) for k in (30, 38, 46)) + x[54:] for x in _text().splitlines(True)]      # a model near the reference

    def hydrogens(x):
        return x + (x[:12] + " HA " + x[16:30] + "%8.3f" % (float(x[30:38]) + 0.9) + x[38:76] + " H\n" if x[12:16] == " CA " else "")

    def alternate(x):
        n = int(x[22:26])
        return x[:16] + "A" + x[17:] + x[:16] + "B" + x[17:30] + "%8.3f" % (float(x[30:38]) + 3.0) + x[38:] if n % 7 == 0 else x

    second = "".join(x[:21] + "B" + x[22:30] + "%8.3f" % (float(x[30:38]) + 40.0) + x[38:] for x in lines)
    hetatm = "".join(("HETATM" + x[6:17] + "MSE" + x[20:]) if int(x[22:26]) == 12 else x for x in lines)
    cases = {"plain": "".join(lines), "hydrogens": "".join(hydrogens(x) for x in lines), "alternate locations": "".join(alternate(x) for x in lines),
             "insertion codes": "".join(x[:26] + "A" + x[27:] if int(x[22:26]) in (20, 21) else x for x in lines), "a second chain": "".join(lines) + "TER\n" + second,
             "two models": "MODEL        1\n" + "".join(lines) + "ENDMDL\nMODEL        2\n" + second + "ENDMDL\n", "CRLF line ends": "".join(x[:-1] + "\r\n" for x in lines),
             "CR line ends": "".join(x[:-1] + "\r" for x in lines), "no line end at the end": "".join(lines)[:-1], "remarks and TER and END": "REMARK   1 made up\n" + "".join(lines) + "TER\nEND\n",
             "one letter for the residue names": "".join(x[:17] + pdbio.THREE2ONE[x[17:20]] + "  " + x[20:] for x in lines), "lower case names": "".join(x[:17] + x[17:20].lower() + x[20:] for x in lines),
             "a modified residue as HETATM": hetatm, "water and a ligand": "".join(lines) + "HETATM 9001  O   HOH A 201       1.000   2.000   3.000  1.00  0.00           O\n",
             "half of the unit": "".join(x for x in lines if int(x[22:26]) <= 30), "numbers the reference does not have": "".join(lines) + lines[-1][:22] + " 999" + lines[-1][26:],
             "no element column": "".join(x[:54] + "\n" for x in lines), "CA atoms only": "".join(x for x in lines if x[12:16] == " CA "), "nothing": "REMARK nothing\nEND\n",
             "every atom at one place": "".join(x[:30] + "   1.000   2.000   3.000" + x[54:] for x in lines), "coordinates that are no numbers": "".join(x[:30] + "     nan     nan     nan" + x[54:] for x in lines),
             "the published way of wide coordinates": "".join(x[:38] + "%8.2f" % (float(x[38:46]) - 1500) + x[46:] if int(x[22:26]) > 40 else x for x in lines)}
    for what, text in cases.items():
        for ranges in (None, [[11, 50]]):
            p = os.path.join(d, "case.pdb")
            with open(p, "w", newline="") as f:
                f.write(text)
            here, there = evaluate(p, ref, ranges), earlier.evaluate(p, ref, ranges)
            assert here == there, f"{what}, ranges {ranges}: {here} with this scorer, {there} with the earlier one"
    assert evaluate(p, ref, None)["GDT_TS"] > 0.0 and len(cases) == 22


if __name__ == "__main__":
    T.main(globals())
