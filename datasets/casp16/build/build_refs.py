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
"""Build the reference structure of every CASP15 and CASP16 regular (tertiary-structure) evaluation unit:
OUT/ref/<unit>.pdb with OUT/manifest.json and OUT/dropped_units.json; then put the references of the units of this
dataset (datasets/casp16/set.json) into datasets/casp16/references/.

    python datasets/casp16/build/build_refs.py --raw RAW [--out OUT]        (OUT: by default RAW/built; datasets/casp16/README.md)

Inputs (downloaded from predictioncenter.org into RAW by fetch_raw.sh):
  casp15_domains_summary.html, casp16_domains_summary.html   (domain defs, class, release date)
  casp15.seq.txt, casp16.T1.seq.txt                           (target sequences)
  x_casp15/      casp15.targets.TS-domains.public_12.20.2022.tar.gz  (official domain files)
  c15oligo/      casp15.targets.oligo.ALL_09.13.2025.tar.gz          (official full complexes)
  c16dom/        casp16.targets_monomer_trimmed2domains.tgz          (official domain files)
  c16mono/Targets_processed/  casp16.targets_monomer.tgz            (official full targets)
  pdb/           RCSB mmCIF files downloaded on demand

Reference source priority per unit (recorded in manifest 'ref_source'):
  casp_domain          official CASP domain-trimmed target file
  casp_target_trimmed  official CASP full target (monomer or complex chain, CASP numbering)
                       trimmed by us to the official domain ranges
  pdb_renumbered       released PDB entry listed by the assessors, chain chosen by sequence,
                       renumbered to the CASP target sequence by exact sequence mapping,
                       trimmed to the domain ranges
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.dirname(HERE)                               # datasets/casp16
ROOT = os.path.dirname(os.path.dirname(SET))              # the repository
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "dfbench", "scoring"))
from parse_domains import parse_domains_summary  # noqa: E402
from pdbio import THREE2ONE, read_fasta, read_mmcif, read_pdb, seq_map, write_pdb  # noqa: E402


# Targets with no assessor-listed PDB id and no public CASP file, for which an RCSB sequence
# search (>=95% identity, protein, experimental) returned exactly one entry, deposited after the
# CASP season by a structural genomics centre matching the CASP target description.
# These are NOT confirmed to be the coordinates CASP used: validated below by comparing scores
# of downloaded CASP models against published values (see validate_published.py / README).
SEQSEARCH_PDB = {'T1175': '9p6d', 'T1177': '9p4u'}


def in_ranges(n, ranges):
    return any(a <= n <= b for a, b in ranges)


def numbering_match(residues, seq):
    """Fraction of residues whose type matches seq[resnum-1]; and count of residues in range."""
    ok = tot = 0
    for r in residues:
        if r['icode']:
            continue
        tot += 1
        if 1 <= r['resnum'] <= len(seq) and THREE2ONE.get(r['resname'], 'X') == seq[r['resnum'] - 1]:
            ok += 1
    return (ok / tot if tot else 0.0), tot


def split_chains(residues):
    chains = {}
    for r in residues:
        chains.setdefault(r['chain'], []).append(r)
    return chains


def _chain_key(n_in, target_np):
    """Sort key (smaller is better): closeness of in-range residue count to the number of
    reference residues CASP used (NP column of the published results), else max coverage."""
    if target_np:
        return abs(n_in - target_np)
    return -n_in


def published_np(raw):
    """Max NP (number of target residues used in evaluation) per unit from results tables."""
    import glob
    out = {}
    files = glob.glob(os.path.join(raw, 'x_regular', 'T*-D*.txt')) + \
        [os.path.join(raw, 'CASP16_prot_domains.scores.csv')]
    for f in files:
        header = None
        for line in open(f):
            if line.startswith('#'):
                header = line[1:].split()
                continue
            p = line.split()
            if not p or not header:
                continue
            row = dict(zip(header, p[1:]))
            m = re.match(r'(T\w+?)TS\d{3}_\d-(D\d+)$', row.get('Model', ''))
            if m and row.get('NP', 'N/A') != 'N/A':
                u = m.group(1) + '-' + m.group(2)
                out[u] = max(out.get(u, 0), int(float(row['NP'])))
    return out


def best_chain_by_numbering(residues, seq, ranges, target_np=None):
    """Among chains of an official CASP file (already in CASP numbering), pick the first chain
    with the most in-range residues whose types match seq with >= 95% identity."""
    best = None
    for ch, rs in split_chains(residues).items():
        frac, tot = numbering_match(rs, seq)
        if frac < 0.95:
            continue
        n_in = len(trim(rs, ranges))
        if best is None or _chain_key(n_in, target_np) < _chain_key(best[0], target_np):
            best = (n_in, ch, rs, frac)
    return best


def has_bb(r):
    names = {a[0] for a in r['atoms']}
    return 'CA' in names


def trim(residues, ranges):
    return [r for r in residues if not r['icode'] and in_ranges(r['resnum'], ranges) and has_bb(r)]


def fetch_cif(pdb, outdir):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, pdb.lower() + '.cif.gz')
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        url = 'https://files.rcsb.org/download/%s.cif.gz' % pdb.upper()
        subprocess.run(['curl', '-sSfL', '--max-time', '300', '-o', path, url], check=True)
    return path


def pdb_chain_renumbered(cif, seq, ranges, target_np=None):
    """Choose the chain whose SEQRES best maps onto the target sequence; renumber residues to
    target indices (1-based). Returns (residues, chain, identity, n_in_range) or None."""
    by_chain, ent_seqs, chain_ent = read_mmcif(cif)
    best = None
    for ch, rs in by_chain.items():
        eseq = ent_seqs.get(chain_ent[ch], '')
        if not eseq:
            continue
        pairs = seq_map(eseq, seq)
        if len(pairs) < 10:
            continue
        ident = sum(eseq[i] == seq[j] for i, j in pairs) / len(pairs)
        m = {i + 1: j + 1 for i, j in pairs}  # label_seq_id -> target index
        out = []
        for r in rs:
            t = m.get(r['label_seq'])
            if t is None:
                continue
            nr = dict(r)
            nr['resnum'] = t
            nr['icode'] = ''
            nr['chain'] = ' '
            out.append(nr)
        n_in = len(trim(out, ranges))
        if ident < 0.95:
            continue
        if best is None or _chain_key(n_in, target_np) < _chain_key(best[3], target_np):
            best = (out, ch, ident, n_in)
    return best


def target_seq(seqs, target):
    if target in seqs:
        return seqs[target]
    base = re.sub(r'v\d+$', '', target)
    if base in seqs:
        return seqs[base]
    # e.g. T1228v2 when only T1228v1 is listed: conformational variants of the same sequence
    # (verified downstream against reference residue types)
    for k in sorted(seqs):
        if re.sub(r'v\d+$', '', k) == base:
            return seqs[k]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default='/tmp/casp_dl/raw')
    ap.add_argument('--out', default=None, help='where manifest.json, dropped_units.json and ref/ are written (default: RAW/built)')
    args = ap.parse_args()
    raw, out = args.raw, os.path.abspath(args.out or os.path.join(args.raw, 'built'))
    refdir = os.path.join(out, 'ref')
    os.makedirs(refdir, exist_ok=True)
    pdbdir = os.path.join(raw, 'pdb')

    manifest, dropped = [], []
    nps = published_np(raw)
    for edition, summ, seqf in [('CASP15', 'casp15_domains_summary.html', 'casp15.seq.txt'),
                                ('CASP16', 'casp16_domains_summary.html', 'casp16.T1.seq.txt')]:
        recs = parse_domains_summary(os.path.join(raw, summ))
        seqs = read_fasta(os.path.join(raw, seqf))
        for rec in recs:
            unit, target, ranges = rec['unit'], rec['target'], rec['ranges']
            base = dict(edition=edition, **rec)
            if rec['classification'] == 'not evaluated':
                dropped.append(dict(base, reason='classified "not evaluated" by assessors'))
                continue
            seq = target_seq(seqs, target)
            if seq is None:
                dropped.append(dict(base, reason='no target sequence in official sequence file'))
                continue
            if len(seq) != rec['target_length']:
                print('WARN length mismatch', unit, len(seq), rec['target_length'])
            src = None
            note = ''
            if edition == 'CASP15':
                f = os.path.join(raw, 'x_casp15', unit + '.pdb')
            else:
                f = os.path.join(raw, 'c16dom', unit + '.pdb')
            if os.path.exists(f):
                res = read_pdb(f)
                res = [r for r in res if has_bb(r)]
                src = 'casp_domain'
                note = os.path.basename(f)
            else:
                # official full targets in CASP numbering
                tnum = re.match(r'T(\d+)', target).group(1)
                cands = []
                if edition == 'CASP15':
                    d = os.path.join(raw, 'c15oligo')
                    for fn in sorted(os.listdir(d)):
                        stem = fn[:-4]
                        if re.match(r'[TH]%s(v\d+)?o?$' % tnum, stem):
                            cands.append(os.path.join(d, fn))
                    # prefer non-variant files
                    cands.sort(key=lambda p: ('v' in os.path.basename(p), p))
                else:
                    d = os.path.join(raw, 'c16mono', 'Targets_processed')
                    for fn in sorted(os.listdir(d)):
                        if fn[:-4].replace('_', '') == target:
                            cands.append(os.path.join(d, fn))
                for f in cands:
                    allres = read_pdb(f)
                    best = best_chain_by_numbering(allres, seq, ranges, nps.get(unit))
                    if best:
                        res = trim(best[2], ranges)
                        src = 'casp_target_trimmed'
                        note = '%s chain %s' % (os.path.basename(f), best[1].strip() or '_')
                        break
                pdb_id = rec['pdb'] or SEQSEARCH_PDB.get(target)
                if src is None and pdb_id:
                    try:
                        cif = fetch_cif(pdb_id, pdbdir)
                        best = pdb_chain_renumbered(cif, seq, ranges, nps.get(unit))
                    except Exception as e:  # noqa: BLE001
                        print('ERR', unit, pdb_id, e)
                        best = None
                    if best:
                        res = trim(best[0], ranges)
                        src = 'pdb_renumbered' if rec['pdb'] else 'pdb_seqsearch'
                        note = '%s chain %s (SEQRES identity to target %.3f)' % (
                            pdb_id, best[1], best[2])
            if src is None:
                dropped.append(dict(base, reason='no public experimental coordinates found '
                                    '(not in public CASP target archives; no released PDB id '
                                    'listed by assessors)' if not rec['pdb'] else
                                    'listed PDB entry could not be mapped to target sequence'))
                continue
            res = trim(res, ranges)
            frac, tot = numbering_match(res, seq)
            if tot < 10 or frac < 0.95:
                dropped.append(dict(base, reason='reference residues do not match target '
                                    'sequence (identity %.2f over %d residues)' % (frac, tot)))
                continue
            pnp = nps.get(unit)
            if pnp and len(res) < 0.8 * pnp:
                dropped.append(dict(base, reason='available coordinates cover only %d residues vs '
                                    '%d used by CASP (published NP); reference not representative'
                                    % (len(res), pnp), ref_source_tried=src, detail=note))
                continue
            path = os.path.join(refdir, unit + '.pdb')
            write_pdb(res, path, chain=' ', remarks=[
                '%s %s evaluation unit %s ranges %s' % (edition, target, unit,
                                                       ','.join('%d-%d' % tuple(r) for r in ranges)),
                'source: %s (%s)' % (src, note)])
            dom_seq = ''.join(seq[i - 1] for a, b in ranges for i in range(a, b + 1))
            manifest.append(dict(
                unit=unit, edition=edition, target=target, classification=rec['classification'],
                release_date=rec['release_date'], pdb=rec['pdb'], type=rec['type'],
                target_length=len(seq), target_sequence=seq, ranges=ranges,
                domain_length=rec['domain_length'], domain_sequence=dom_seq,
                n_ref_residues=len(res), casp_published_NP=pnp, ref_seq_identity=round(frac, 4),
                ref_file=os.path.relpath(path, out), ref_source=src, ref_source_detail=note))
    with open(os.path.join(out, 'manifest.json'), 'w') as fh:
        json.dump(manifest, fh, indent=1)
    with open(os.path.join(out, 'dropped_units.json'), 'w') as fh:
        json.dump(dropped, fh, indent=1)
    from collections import Counter
    print('kept', Counter((m['edition'], m['ref_source']) for m in manifest))
    print('kept by class', sorted(Counter((m['edition'], m['classification']) for m in manifest).items()))
    print('dropped', len(dropped))
    for d in dropped:
        print('  ', d['edition'], d['unit'], d['classification'], d['pdb'], d['reason'])
    # this dataset's layout: the reference of every unit of set.json, under the path set.json gives it
    units = [u for t in json.load(open(os.path.join(SET, 'set.json')))['targets'] for u in t['units']]
    lacking = [u['unit'] for u in units if not os.path.exists(os.path.join(refdir, u['unit'] + '.pdb'))]
    if lacking:
        sys.exit('no reference was built for %d units of set.json: %s' % (len(lacking), ' '.join(lacking)))
    os.makedirs(os.path.join(SET, 'references'), exist_ok=True)
    for u in units:
        with open(os.path.join(refdir, u['unit'] + '.pdb')) as f, open(os.path.join(SET, u['reference']), 'w') as g:
            g.write(f.read())
    print('%d references of the set written to %s' % (len(units), os.path.join(SET, 'references')))


if __name__ == '__main__':
    main()
