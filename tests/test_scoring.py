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
"""The scorer, on made-up structures: no reference of a real target is needed.

    python -m pytest tests/test_scoring.py        or        python tests/test_scoring.py

An agent may write anything into model.pdb. Two things were written that the TMscore program does not return on:
coordinates that are not numbers, and every residue at the same place. The scorer must give zero for both at once, score
what is left of a model when only part of its atoms are not numbers, and still give a model that equals the reference
full marks. Then the way a run scores a session's model (run.py): the agent's numbering 1..L is mapped to the target's
own, residues the target does not score are dropped, each evaluation unit is scored against its own reference, a
session without a model scores zero on every unit, and a scorer that fails is recorded with the unit, not raised.
What files that no careful program writes do to the scorer (one residue with thousands of atoms, a line cut short, a
coordinate too wide for its columns, residues without a name or out of order) is in tests/test_scoring_hard.py.

The measures themselves are held here too, so that a wrong one is seen where neither the earlier code nor a reference
structure is at hand (a hosted runner, a contributor's machine): GDT_TS and GDT_HA are two measures and both
percentages, the TM-score is the program's to four places, and the lDDT is the one docs/rules.md defines, computed here
pair by pair; symmetric names are swapped only where that raises a residue's score; an atom with one coordinate that is
no number is left out and nothing else; a residue with an insertion code is not scored; of a file of several models the
first is scored; a residue numbered 0 is no residue of the sequence.
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support as T  # noqa: E402


def _scored(d, ref, name, text, ranges):
    from dfbench.scoring.score import evaluate
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(text)
    t0 = time.time()
    r = evaluate(p, ref, ranges)
    assert time.time() - t0 < 30, f"{name}: the scorer took {time.time() - t0:.0f} s"
    return r


def test_models_that_are_no_structure():
    T.needs_scorer()
    d = T.scratch("scoring_no_structure")
    lines = T.pdb("A" * 60).splitlines(True)                              # N, CA, C, O of 60 residues on a helix-like path
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write("".join(lines))
    same = _scored(d, ref, "same.pdb", "".join(lines), [[1, 60]])
    assert same["GDT_TS"] == 100.0 and same["TM_score"] == 1.0 and same["lDDT"] == 1.0, same
    nan = _scored(d, ref, "nan.pdb", "".join(x[:30] + "     nan     nan     nan" + x[54:] for x in lines), [[1, 60]])
    assert nan["GDT_TS"] == 0.0 and nan["TM_score"] == 0.0 and nan["lDDT"] == 0.0, nan
    point = _scored(d, ref, "point.pdb", "".join(x[:30] + "   1.458   0.000   0.000" + x[54:] for x in lines), [[1, 60]])
    assert point["GDT_TS"] == 0.0 and point["TM_score"] == 0.0 and point["lDDT"] == 0.0 and point.get("degenerate"), point
    half = _scored(d, ref, "half.pdb", "".join((x[:30] + "     nan     nan     nan" + x[54:]) if i < len(lines) // 2 else x for i, x in enumerate(lines)), [[1, 60]])
    assert 45.0 <= half["GDT_TS"] <= 55.0 and half["n_model_residues_in_unit"] == 30 and not half.get("degenerate"), half
    empty = _scored(d, ref, "empty.pdb", "REMARK nothing\nEND\n", [[1, 60]])
    assert empty["GDT_TS"] == 0.0 and empty["TM_score"] == 0.0 and empty["lDDT"] == 0.0 and empty["n_model_residues_in_unit"] == 0, empty
    words = _scored(d, ref, "words.pdb", "I could not finish the model, sorry.\nATOM broken line\n", [[1, 60]])
    assert words["GDT_TS"] == 0.0 and words["lDDT"] == 0.0, words


def test_a_model_is_scored_on_the_residues_of_the_unit_and_by_residue_number():
    T.needs_scorer()
    d = T.scratch("scoring_units")
    seq = T.sequence(7, 60)
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:                                            # the reference of a unit: residues 21-60 only
        f.write("".join(x for x in T.pdb(seq, None, None, T.REFERENCE_ATOMS).splitlines(True) if int(x[22:26]) > 20))
    whole = T.pdb(seq)
    full = _scored(d, ref, "whole.pdb", whole, [[21, 60]])
    assert full["GDT_TS"] == 100.0 and full["n_ref_residues"] == 40 and full["n_model_residues_in_unit"] == 40, full
    assert 0.5 < full["lDDT"] < 1.0 and full["lDDT_CA"] == 1.0, f"the reference has CB atoms the model lacks: they count against it in the all-atom lDDT: {full}"
    part = _scored(d, ref, "part.pdb", "".join(x for x in whole.splitlines(True) if int(x[22:26]) <= 40), [[21, 60]])
    assert part["GDT_TS"] == 50.0 and part["n_model_residues_in_unit"] == 20, f"half of the unit is missing in the model: half the score: {part}"
    bent_ref = os.path.join(d, "bent_ref.pdb")                          # (a helix moved on by one residue is the same helix: a shape with a bend tells)
    with open(bent_ref, "w") as f:
        f.write("".join(x for x in T.pdb(seq, 40, None, T.REFERENCE_ATOMS).splitlines(True) if int(x[22:26]) > 20))
    assert _scored(d, bent_ref, "bent_same.pdb", T.pdb(seq, 40), [[21, 60]])["GDT_TS"] == 100.0
    shifted = _scored(d, bent_ref, "shifted.pdb", T.pdb(seq, 40, [i + 2 for i in range(60)]), [[21, 60]])
    assert shifted["GDT_TS"] < 100.0 and shifted["n_resname_mismatch"] >= 35, f"residues correspond by number: a model numbered one residue off is another model: {shifted}"
    narrow = _scored(d, ref, "narrow.pdb", whole, [[21, 30]])
    assert narrow["n_model_residues_in_unit"] == 10 and narrow["GDT_TS"] == 25.0, f"only the residues in the ranges are taken from the model, and the whole reference counts: {narrow}"
    two = _scored(d, ref, "two_chains.pdb", whole + "TER\n" + T.pdb(seq, 5).replace(" A", " B"), [[21, 60]])
    assert two["GDT_TS"] == 100.0, f"of a model with two chains the first is scored: {two}"
    bent = _scored(d, ref, "bent.pdb", T.pdb(seq, 40), [[21, 60]])
    assert 40.0 < bent["GDT_TS"] < 100.0 and 0.0 < bent["TM_score"] < 1.0 and bent["GDT_HA"] <= bent["GDT_TS"], bent


def test_side_chain_names_that_are_interchangeable_do_not_cost_score():
    T.needs_scorer()
    d = T.scratch("scoring_symmetric")
    atoms = T.REFERENCE_ATOMS + (("CG", (-1.6, 2.2, -0.2)), ("OD1", (-2.7, 2.0, 0.4)), ("OD2", (-1.3, 3.3, -0.6)))
    text = T.pdb("D" * 30, None, None, atoms)
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write(text)
    swapped = text.replace(" OD1 ", " XXX ").replace(" OD2 ", " OD1 ").replace(" XXX ", " OD2 ")      # the two oxygens of every aspartate named the other way round
    assert swapped != text
    r = _scored(d, ref, "swapped.pdb", swapped, None)
    assert r["lDDT"] == 1.0 and r["GDT_TS"] == 100.0, r


def test_how_a_run_scores_the_model_of_a_session():
    T.needs_scorer()
    from dfbench import datasets
    from dfbench import run as R
    d = T.scratch("scoring_run")
    recs = {r["target"]: r for r in datasets.load(T.dataset(d))}
    model = os.path.join(d, "model.pdb")

    def write(rec, bend=None, upto=None):
        with open(model, "w") as f:
            f.write("".join(x for x in T.pdb(rec["sequence"], bend).splitlines(True) if upto is None or int(x[22:26]) <= upto) + "TER\nEND\n")

    # M3: the references are numbered from 11; the agent numbers its model from 1
    write(recs["M3"])
    s = R.score(model, recs["M3"], os.path.join(d, "m3.scored.pdb"))
    assert list(s) == ["M3-D1"] and s["M3-D1"]["GDT_TS"] == 100.0 and s["M3-D1"]["n_model_residues_in_unit"] == 52, s
    with open(os.path.join(d, "m3.scored.pdb")) as f:
        numbers = sorted({int(x[22:26]) for x in f if x.startswith("ATOM")})
    assert numbers == list(range(11, 63)), "the model as it was scored carries the target's own numbers"
    # M4: its last residue has no number in the target's numbering: the model's atoms there are left out, and the reference counts them as missing
    write(recs["M4"])
    s = R.score(model, recs["M4"], os.path.join(d, "m4.scored.pdb"))
    with open(os.path.join(d, "m4.scored.pdb")) as f:
        assert max(int(x[22:26]) for x in f if x.startswith("ATOM")) == 57, "a residue without a number is left out of the model as it is scored"
    assert s["M4-D1"]["n_model_residues_in_unit"] == 57 and s["M4-D1"]["GDT_TS"] == round(100 * 57 / 58, 2), s
    # M2: two evaluation units, each against its own reference, each superposed on its own
    write(recs["M2"], bend=23)
    s = R.score(model, recs["M2"], os.path.join(d, "m2.scored.pdb"))
    assert list(s) == ["M2-D1", "M2-D2"] and s["M2-D1"]["GDT_TS"] == 100.0 and s["M2-D2"]["GDT_TS"] < 100.0, s
    write(recs["M2"], upto=23)                                           # a model of the first half only: the second unit has nothing
    s = R.score(model, recs["M2"], os.path.join(d, "m2.scored.pdb"))
    assert s["M2-D1"]["GDT_TS"] == 100.0 and s["M2-D2"]["GDT_TS"] == 0.0 and s["M2-D2"]["lDDT"] == 0.0, s
    # no model: zero on every unit, and nothing is written
    s = R.score(None, recs["M2"], os.path.join(d, "none.scored.pdb"))
    assert s == {"M2-D1": dict(GDT_TS=0.0, TM_score=0.0), "M2-D2": dict(GDT_TS=0.0, TM_score=0.0)} and not os.path.exists(os.path.join(d, "none.scored.pdb")), s
    # numbers the sequence does not have, and lines that are no atoms, are passed over
    write(recs["M1"])
    with open(model, "a") as f:
        f.write("ATOM    999  CA  ALA A 999       0.000   0.000   0.000  1.00  0.00           C\nATOM    999  CA  ALA A  xx       0.000   0.000   0.000\n")
    s = R.score(model, recs["M1"], os.path.join(d, "m1.scored.pdb"))
    assert s["M1-D1"]["GDT_TS"] == 100.0, s
    # a scorer that fails on a unit (here: its reference is gone) is recorded with the unit, and the unit scores zero
    broken = dict(recs["M1"], units=[dict(recs["M1"]["units"][0], reference_path=os.path.join(d, "no_such_reference.pdb"))])
    s = R.score(model, broken, os.path.join(d, "m1.scored.pdb"))
    assert s["M1-D1"]["GDT_TS"] == 0.0 and s["M1-D1"]["TM_score"] == 0.0 and "error" in s["M1-D1"], s


# ------------------------------------------------------------------------------------------------ the measures themselves
# Each of these was a fault no test saw without the earlier code or the reference structures: the tests above ask GDT_TS,
# the TM-score and the lDDT at 0 and at 100, a few exact GDT_TS values where GDT_HA is the same number, and the lDDT by a range.
def _atom_places(lines):
    """{(residue number, atom name): (x, y, z)} of ATOM lines."""
    return {(int(x[22:26]), x[12:16].strip()): tuple(float(x[k:k + 8]) for k in (30, 38, 46)) for x in lines if x.startswith("ATOM")}


def _lddt_by_its_definition(model, reference):
    """docs/rules.md, Scoring: of the pairs of atoms of different residues that lie within 15 A of each other in the reference,
    the share whose distance the model keeps to within 0.5, 1, 2 and 4 A; a pair with an atom the model lacks keeps nothing.
    model, reference: {(residue number, atom name): place}, the reference's heavy atoms only. -> (the lDDT, the number of pairs)"""
    pairs = [(a, b) for a in reference for b in reference if a < b and a[0] != b[0] and math.dist(reference[a], reference[b]) < 15.0]
    kept = sum(sum(abs(math.dist(model[a], model[b]) - math.dist(reference[a], reference[b])) < c for c in (0.5, 1, 2, 4)) for a, b in pairs if a in model and b in model)
    return kept / (4 * len(pairs)), len(pairs)


def test_gdt_ts_and_gdt_ha_are_two_measures_and_both_percentages():
    """GDT_TS is the mean share of CA atoms within 1, 2, 4 and 8 A, GDT_HA within 0.5, 1, 2 and 4 A, both 0 to 100. A model
    that is the reference has 100 on both (GDT_HA without its percent read 1.0), and of a model that is partly off GDT_HA is
    the smaller (GDT_TS given GDT_HA's value, the primary score wrong on every unit, passed: `GDT_HA <= GDT_TS` holds for it)."""
    T.needs_scorer()
    d = T.scratch("scoring_two_gdt")
    seq = T.sequence(7, 60)
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write(T.pdb(seq, None, None, T.REFERENCE_ATOMS))
    same = _scored(d, ref, "same.pdb", T.pdb(seq), [[1, 60]])
    assert (same["GDT_TS"], same["GDT_HA"], same["TM_score"]) == (100.0, 100.0, 1.0), same
    bent = _scored(d, ref, "bent.pdb", T.pdb(seq, 40), [[1, 60]])
    assert 1.0 < bent["GDT_HA"] < bent["GDT_TS"] < 100.0, bent


def test_the_tm_score_is_the_programs_to_four_places():
    """The TM-score of a unit is the one the TM-score program prints, four places; nothing is rounded before a mean
    (docs/results.md). Rounded to two places it passed every test."""
    T.needs_scorer()
    from dfbench.scoring import score
    d = T.scratch("scoring_tm_places")
    seq = T.sequence(7, 60)
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write(T.pdb(seq, None, None, T.REFERENCE_ATOMS))
    r = _scored(d, ref, "bent.pdb", T.pdb(seq, 40), [[1, 60]])
    program = score.run_tmscore(os.path.join(d, "bent.pdb"), ref)
    assert r["TM_score"] == round(program["tm"], 4) and r["TM_score"] != round(r["TM_score"], 2) and 0.3 < r["TM_score"] < 0.9, (r["TM_score"], program["tm"])


def test_the_lddt_is_the_one_the_rules_define():
    """The lDDT of a model that is neither the reference nor nothing (the chain with a bend, one atom moved, no CB atoms),
    against a reference with a terminal OXT and a deuterium, which are no heavy atoms of the measure: the scorer's value
    is the definition's, computed here pair by pair. (Another threshold, another radius, the pairs inside a residue, the
    OXT or the deuterium counted: each gave another number, and each passed.)"""
    T.needs_scorer()
    d = T.scratch("scoring_lddt")
    seq = "A" * 30
    reference = T.pdb(seq, None, None, T.REFERENCE_ATOMS).splitlines(True)
    reference.append("ATOM    999  OXT ALA A  30       1.000   2.000  44.000  1.00  0.00           O\n")
    reference.append("ATOM   1000  D1  ALA A  29       0.500   1.500  42.000  1.00  0.00           D\n")
    model = T.pdb(seq, 18).splitlines(True)
    assert model[5][12:16] == " CA " and int(model[5][22:26]) == 2
    model[5] = model[5][:30] + "%8.3f" % (float(model[5][30:38]) + 3.0) + model[5][38:]          # the CA of residue 2, moved by 3 A
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write("".join(reference) + "END\n")
    got = _scored(d, ref, "model.pdb", "".join(model) + "END\n", [[1, 30]])
    heavy = {k: v for k, v in _atom_places(reference).items() if k[1] != "OXT" and not k[1].startswith("D")}
    want, pairs = _lddt_by_its_definition(_atom_places(model), heavy)
    assert len(heavy) == 150 and pairs > 5000 and 0.2 < want < 0.95, (len(heavy), pairs, want)
    assert abs(got["lDDT"] - round(want, 4)) < 1e-9, f"the scorer's lDDT is {got['lDDT']}, the definition gives {want:.6f}"
    # ... and the CA-only lDDT is the same measure over the CA atoms alone
    want_ca, _ = _lddt_by_its_definition({k: v for k, v in _atom_places(model).items() if k[1] == "CA"}, {k: v for k, v in heavy.items() if k[1] == "CA"})
    assert 0.2 < want_ca < 0.95 and abs(got["lDDT_CA"] - round(want_ca, 4)) < 1e-9, (got["lDDT_CA"], want_ca)


def test_symmetric_names_are_swapped_only_where_that_raises_the_residues_score():
    """The two oxygens of an aspartate are interchangeable: a residue's names are swapped where that raises its own score,
    and only there. Two aspartates whose oxygens the model has where the swap of either residue alone leaves its score as
    it is (a tie), and both swaps together give another: the lDDT is that of the names as written. (Swapped on a tie as
    well, both residues are, and the lDDT is another number; a published model has such a unit.)"""
    T.needs_scorer()
    from dfbench.scoring import pdbio, score
    d = T.scratch("scoring_symmetric_tie")
    offsets = T.REFERENCE_ATOMS + (("CG", (-1.6, 2.2, -0.2)), ("OD1", (-2.7, 2.0, 0.4)), ("OD2", (-1.3, 3.3, -0.6)))
    moved = {(1, "OD1"): (-0.77, 0.836, 1.593), (1, "OD2"): (0.263, 3.074, -0.072), (2, "OD1"): (-2.18, 4.732, 1.497), (2, "OD2"): (-1.106, 4.859, 0.872)}

    def written(name, model):
        lines = T.pdb("DD", None, None, offsets).splitlines(True)
        if model:
            lines = [x[:30] + "%8.3f%8.3f%8.3f" % moved[k] + x[54:] if k in moved else x for x, k in ((x, (int(x[22:26]), x[12:16].strip())) for x in lines)]
        with open(os.path.join(d, name), "w") as f:
            f.write("".join(lines))
        return pdbio.read_pdb(os.path.join(d, name)), _atom_places(lines)

    (ref, ref_places), (model, model_places) = written("ref.pdb", False), written("model.pdb", True)
    as_written, pairs = _lddt_by_its_definition(model_places, ref_places)
    swapped = lambda places, *residues: {(k[0], {"OD1": "OD2", "OD2": "OD1"}.get(k[1], k[1]) if k[0] in residues else k[1]): v for k, v in places.items()}
    one, two, both = (_lddt_by_its_definition(swapped(model_places, *residues), ref_places)[0] for residues in ((1,), (2,), (1, 2)))
    assert pairs == 64 and 0.5 < as_written < 1.0 and one == two == as_written and abs(both - as_written) > 0.001, f"the case this is about: {(pairs, as_written, one, two, both)}"
    assert abs(score.lddt(model, ref) - as_written) < 1e-12, (score.lddt(model, ref), as_written, both)


def test_an_atom_with_one_coordinate_that_is_no_number_is_left_out_and_nothing_else():
    """Atoms whose coordinates are not numbers are left out. One CA whose x alone is `nan`: that atom goes, the rest of the
    model is scored. (Kept, it went to the TM-score program, which did not return on it: the unit scored 0 after a minute.)"""
    T.needs_scorer()
    d = T.scratch("scoring_one_nan")
    lines = T.pdb("A" * 60).splitlines(True)
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write("".join(lines))
    assert lines[1][12:16] == " CA "
    lines[1] = lines[1][:30] + "     nan" + lines[1][38:]
    r = _scored(d, ref, "model.pdb", "".join(lines), [[1, 60]])
    assert not r.get("degenerate") and "error" not in r and (r["GDT_TS"], r["n_model_residues_in_unit"]) == (round(100 * 59 / 60, 2), 60), r


def test_a_residue_of_the_model_with_an_insertion_code_is_not_scored():
    """Residues correspond by number. A residue the model writes with an insertion code (30A) is no residue of the target's
    numbering: its atoms, far from everything, take no part, whether the model's chain is found or named."""
    T.needs_scorer()
    from dfbench.scoring.score import evaluate
    d = T.scratch("scoring_insertion_code")
    lines = T.pdb("A" * 60).splitlines(True)
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write("".join(lines))
    far = [x[:26] + "A" + x[27:30] + "  50.000  50.000  50.000" + x[54:] for x in lines if int(x[22:26]) == 30]
    for text in ("".join(lines + far), "".join(far + lines)):             # behind the model's residues, and before them
        r = _scored(d, ref, "model.pdb", text, [[1, 60]])
        assert (r["n_model_residues_in_unit"], r["GDT_TS"], r["lDDT"]) == (60, 100.0, 1.0), r
        r = evaluate(os.path.join(d, "model.pdb"), ref, [[1, 60]], chain="A")
        assert (r["n_model_residues_in_unit"], r["GDT_TS"], r["lDDT"]) == (60, 100.0, 1.0), f"with the chain named: {r}"


def test_of_a_file_of_several_models_the_first_is_scored():
    """Of a file with MODEL records the first model is read, up to its ENDMDL. A first model of residues 1 to 30 and a second
    of residues 31 to 60, each placed right: the unit is scored on 30 of its 60 residues. (Read to the end of the file, the
    two halves were one whole model.)"""
    T.needs_scorer()
    d = T.scratch("scoring_several_models")
    lines = T.pdb("A" * 60).splitlines(True)
    ref = os.path.join(d, "ref.pdb")
    with open(ref, "w") as f:
        f.write("".join(lines))
    first, second = [x for x in lines if int(x[22:26]) <= 30], [x for x in lines if int(x[22:26]) > 30]
    r = _scored(d, ref, "model.pdb", "MODEL        1\n" + "".join(first) + "ENDMDL\nMODEL        2\n" + "".join(second) + "ENDMDL\nEND\n", [[1, 60]])
    assert (r["n_model_residues_in_unit"], r["GDT_TS"]) == (30, 50.0), r


def test_a_residue_numbered_zero_is_no_residue_of_the_sequence():
    """The agent numbers the residues 1..L along its sequence (run.renumber). A residue 0 (an agent that counted from 0 wrote
    one) is nothing the sequence has: its lines are left out, and no residue of the target gets its atoms. (Taken for the
    residue before the first, it got the number of the last one.)"""
    from dfbench import run as R
    d = T.scratch("scoring_residue_zero")
    lines = T.pdb("ACDEF").splitlines(True)
    with open(os.path.join(d, "model.pdb"), "w") as f:
        f.write("".join([x[:22] + "%4d" % 0 + x[26:] for x in lines[:4]] + lines))            # the atoms of residue 1 once more, numbered 0, first in the file
    out = R.renumber(os.path.join(d, "model.pdb"), [11, 12, 13, 14, 15], os.path.join(d, "scored.pdb"))
    with open(out) as f:
        numbers = [int(x[22:26]) for x in f if x.startswith("ATOM")]
    assert numbers == [n for n in (11, 12, 13, 14, 15) for _ in range(4)], numbers


def test_the_lines_of_a_run_hold_the_scorers_measures_each_under_its_name():
    """A run's line of a unit holds the scorer's measures: gdt_ts is GDT_TS, gdt_ha is GDT_HA, tm the TM-score, lddt and
    lddt_ca the two lDDT values as percentages; the summary's means and medians are over the lines, each to its places
    (four lines, so that a median is the mean of the two in the middle: with three it was one of the lines, and a
    summary that took the lower or the upper one of the two passed every test).
    Asked of a run whose sessions are stood in for (run.fold() replaced by one that leaves a model with a bend, of which
    the measures differ from each other), so that it needs no sandbox: every other test of a run's lines needs a session,
    and on a machine that cannot run one (a hosted runner) every line's gdt_ts taken from GDT_HA, or the lDDT without
    its percent, passed."""
    T.needs_scorer()
    import json
    import statistics
    from dfbench import datasets
    from dfbench import run as R
    d = T.scratch("scoring_lines_of_a_run")
    ds, ag = T.dataset(d), T.agent(d, "model")
    recs = {r["target"]: r for r in datasets.load(ds)}
    bend = {"M1": 29, "M2": 24, "M3": 31}                                # where the model of each target leaves the reference

    def session(wd, rec, *args, **kw):
        """Stands for run.fold(): a session that ended well and left a model, with the files a run reads of it."""
        os.makedirs(wd)
        os.makedirs(wd + ".trace")
        with open(os.path.join(wd, "model.pdb"), "w") as f:
            f.write(T.pdb(rec["sequence"], bend[rec["target"]]) + "TER\nEND\n")
        res = dict(ok=True, final="the model is in model.pdb", minutes=1.0, turns=3, cost_usd=None, stop="ended", harness="model", model="none", provider="none", api="none")
        with open(os.path.join(wd + ".trace", "raw.jsonl"), "w") as f:
            f.write(json.dumps(dict(t=1.0, line=json.dumps({"type": "result", "is_error": False, "num_turns": 3, "result": res["final"]}))) + "\n")
        with open(os.path.join(wd + ".trace", "result.json"), "w") as f:
            json.dump(res, f)
        return os.path.join(wd, "model.pdb"), res

    real, R.fold = R.fold, session
    try:
        summary = T.run("r", ag, d, ds, only=sorted(bend))
    finally:
        R.fold = real
    lines = T.units(d, "r")
    assert sorted(lines) == ["M1-D1", "M2-D1", "M2-D2", "M3-D1"] and all(x["model"] and not x.get("error") for x in lines.values()), lines
    want = {}
    for t in bend:                                                       # what the scorer gives the same models, asked directly
        with open(os.path.join(d, "again.pdb"), "w") as f:
            f.write(T.pdb(recs[t]["sequence"], bend[t]) + "TER\nEND\n")
        want.update(R.score(os.path.join(d, "again.pdb"), recs[t], os.path.join(d, "again.scored.pdb")))
    for unit, s in want.items():
        got = lines[unit]
        assert (got["gdt_ts"], got["gdt_ha"], got["tm"], got["lddt"], got["lddt_ca"]) == (s["GDT_TS"], s["GDT_HA"], s["TM_score"], round(100 * s["lDDT"], 2), round(100 * s["lDDT_CA"], 2)), (unit, got, s)
    # the models were chosen so that a measure under another's name shows: on the units with the bend the five numbers differ
    for unit in ("M2-D2", "M3-D1"):
        s = want[unit]
        assert 1.0 < s["GDT_HA"] < s["GDT_TS"] < 100.0 and 0.01 < s["lDDT"] < 0.99 and s["lDDT"] != s["lDDT_CA"] and 0.0 < s["TM_score"] < 1.0, (unit, s)
        assert len({s["GDT_TS"], s["GDT_HA"], round(100 * s["lDDT"], 2), round(100 * s["lDDT_CA"], 2), 100 * s["TM_score"]}) == 5, (unit, s)
    assert summary["units"] == 4 and summary["targets"] == 3 and summary["targets_without_model"] == 0, summary
    # ... and so that every number of the summary shows its places: with bends that gave a mean TM-score of 0.5903, which
    # is 0.59 to three places and to two, a summary that rounded it to two passed. And so that a median shows that it is
    # one: it lies between two lines, and is neither of them at the places the summary keeps.
    for name, of, measure, places in (("gdt_ts_mean", statistics.mean, "gdt_ts", 1), ("gdt_ts_median", statistics.median, "gdt_ts", 1), ("lddt_mean", statistics.mean, "lddt", 1),
                                      ("tm_mean", statistics.mean, "tm", 3), ("tm_median", statistics.median, "tm", 3)):
        values = [line[measure] for line in lines.values()]
        x = of(values)
        assert summary[name] == round(x, places) and len({round(x, places - 1), round(x, places), round(x, places + 1)}) == 3, (name, x, summary)
        if of is statistics.median:
            assert round(statistics.median_low(values), places) != round(x, places) != round(statistics.median_high(values), places), (name, sorted(values))


def test_heavy_atoms_per_residue():
    from dfbench import run as R
    d = T.scratch("scoring_atoms")
    p = os.path.join(d, "model.pdb")
    with open(p, "w") as f:
        f.write(T.pdb("A" * 10))
    assert R.atoms_per_residue(p) == 4.0
    with open(p, "w") as f:
        f.write(T.pdb("A" * 10, None, None, T.REFERENCE_ATOMS + (("HA", (0.3, 0.3, 0.3)),)))      # hydrogens do not count
    assert R.atoms_per_residue(p) == 5.0
    with open(p, "w") as f:
        f.write("nothing\n")
    assert R.atoms_per_residue(p) == 0.0


if __name__ == "__main__":
    T.main(globals())
