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
"""Minimal PDB / mmCIF reading, writing and sequence alignment helpers (no external deps).

Residues are represented as dicts:
    {'chain': str, 'resnum': int, 'icode': str, 'resname': str,
     'atoms': [(atom_name, element, np.array([x, y, z]), bfactor), ...]}
"""
import gzip
import shlex

import numpy as np

THREE2ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E',
    'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F',
    'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V',
    # common modified residues
    'MSE': 'M', 'SEC': 'U', 'PYL': 'O', 'HSD': 'H', 'HSE': 'H', 'HSP': 'H', 'HIE': 'H',
    'HID': 'H', 'HIP': 'H', 'CSO': 'C', 'SEP': 'S', 'TPO': 'T', 'PTR': 'Y', 'MLY': 'K',
    'KCX': 'K', 'LLP': 'K', 'CME': 'C', 'OCS': 'C', 'CSD': 'C', 'HYP': 'P', 'PCA': 'Q',
    'UNK': 'X',
}
ONE2THREE = dict(A='ALA', R='ARG', N='ASN', D='ASP', C='CYS', Q='GLN', E='GLU', G='GLY', H='HIS', I='ILE', L='LEU', K='LYS', M='MET', F='PHE',
                 P='PRO', S='SER', T='THR', W='TRP', Y='TYR', V='VAL')            # the twenty standard amino acids
MODIFIED_TO_STD = {'MSE': 'MET', 'CSO': 'CYS', 'SEP': 'SER', 'TPO': 'THR', 'PTR': 'TYR',
                   'MLY': 'LYS', 'KCX': 'LYS', 'LLP': 'LYS', 'CME': 'CYS', 'OCS': 'CYS',
                   'CSD': 'CYS', 'HYP': 'PRO', 'PCA': 'GLN'}
# The most atoms one residue may have (read_pdb). A residue of a protein has 27 at most, its hydrogens counted (tryptophan or
# arginine at an end of the chain), the largest modified residue about 50. A file with more under one residue number (of a model:
# in its chain, without an insertion code) is no model of a protein, and reading it is given up at that residue.
MOST_ATOMS = 100


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def read_pdb(path, first_model_only=True, keep_hetatm_modres=True, model=False):
    """Parse ATOM (and HETATM for known modified amino acids) into residue list, in file order.
    Alternate locations: keep blank or the first altloc encountered per atom name.
    An atom line that cannot be read (cut short; a residue number or a coordinate that is no number) is passed over. A file
    with more than MOST_ATOMS atoms in one residue is not read: ValueError.
    model: the file is a model to be scored (score.evaluate), and only what a score takes from it is read: the residues of its
    first chain (the chain of the first atom line that is read) that have no insertion code. Every other atom line is passed
    over, so that neither MOST_ATOMS nor the memory of the reading reaches it: a session may write 500 MB into the file, and
    what is kept of it is bounded by the residue numbers (four columns) and MOST_ATOMS."""
    residues = []
    index = {}
    names = []                                        # of each residue, the atom names it has: one lookup per atom line
    first = None                                      # the chain of the first atom line that is read
    with _open(path) as fh:
        for line in fh:
            rec = line[:6]
            if rec.startswith('ENDMDL') and first_model_only and first is not None:
                break
            if not (rec == 'ATOM  ' or (rec == 'HETATM' and keep_hetatm_modres)):
                continue
            resname = line[17:20].strip()
            if rec == 'HETATM' and resname not in MODIFIED_TO_STD:
                continue
            name = line[12:16].strip()
            try:                                      # (a file whose session ended while it wrote ends in such a line: the rest of it is a model)
                altloc = line[16]
                chain = line[21]
                resnum = int(line[22:26])
                icode = line[26].strip()
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            except (ValueError, IndexError):
                continue
            if first is None:
                first = chain
            if model and (chain != first or icode):
                continue
            try:
                b = float(line[60:66])
            except ValueError:
                b = 0.0
            elem = line[76:78].strip() if len(line) >= 78 else ''
            if not elem:
                elem = name.lstrip('0123456789')[:1]
            key = (chain, resnum, icode)
            if key not in index:
                index[key] = len(residues)
                residues.append({'chain': chain, 'resnum': resnum, 'icode': icode,
                                 'resname': resname, 'atoms': []})
                names.append(set())
            res = residues[index[key]]
            if name in names[index[key]]:
                continue  # altloc duplicate
            if altloc not in (' ', 'A', '1') and altloc != res.get('_alt', altloc):
                pass
            if len(res['atoms']) >= MOST_ATOMS:
                raise ValueError(f"more than {MOST_ATOMS} atoms in residue {resnum}: this is no model of a protein")
            names[index[key]].add(name)
            res['atoms'].append((name, elem, xyz, b))
    return residues


def reads_as_amino_acid(resname):
    """True if the TM-score program takes a residue written under this name for an amino acid and finds every column of its
    lines in place: three ASCII characters, not two blanks and not a blank and a D in front. (Such a name is a nucleotide to the
    program, which then reads the residue's C3' atom and not its CA; a character of more than one byte moves every column
    behind it.)"""
    name = '%3s' % resname
    return len(name) == 3 and name.isascii() and not (name[0] == ' ' and name[1] in ' D')


def write_pdb(residues, path, chain=None, remarks=(), names=None):
    """names: {residue number: residue name of the reference}, given when the file is a model for the TM-score program. Whether
    the program reads a residue must not depend on what the model called it: a residue whose name the program would not take for
    an amino acid (reads_as_amino_acid) is written under the reference's name at its number, or as UNK."""
    lines = ['REMARK %s' % r for r in remarks]
    serial = 1
    for res in residues:
        ch = chain if chain is not None else (res['chain'] or ' ')
        resname = MODIFIED_TO_STD.get(res['resname'], res['resname'])
        if len(resname.strip()) == 1 and any(a[0] == 'CA' for a in res['atoms']):
            # an amino acid named by its one letter ("S" for SER): written right-justified it reads as a nucleotide to TMscore,
            # which then finds no C3' atom and crashes. A residue with a CA atom is an amino acid: give it its three letters.
            resname = ONE2THREE.get(resname.strip().upper(), resname)
        if names is not None and not reads_as_amino_acid(resname):
            resname = names.get(res['resnum'], '')
            if not reads_as_amino_acid(resname):
                resname = 'UNK'
        for name, elem, xyz, b in res['atoms']:
            if elem.upper() == 'SE' and resname == 'MET' and name == 'SE':
                name, elem = 'SD', 'S'
            nm = name if len(name) == 4 else ' ' + name.ljust(3)
            lines.append('ATOM  %5d %-4s %3s %1s%4d%1s   %8.3f%8.3f%8.3f%6.2f%6.2f          %2s'
                         % (serial % 100000, nm, resname, ch, res['resnum'], res['icode'] or ' ',
                            xyz[0], xyz[1], xyz[2], 1.0, b, elem.upper()))
            serial += 1
    lines.append('TER')
    lines.append('END')
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith('>'):
            name = line[1:].split()[0]
            if name in seqs:  # duplicate header (e.g. T1132 twice in casp15.seq.txt)
                name = None
                continue
            seqs[name] = ''
        elif name:
            seqs[name] += line
    return seqs


# ------------------------------------------------------------------ mmCIF (atom_site only)

def _cif_loop(lines, start):
    """Return (columns, rows, next_index) for a loop_ starting at lines[start] == 'loop_'."""
    cols = []
    i = start + 1
    while i < len(lines) and lines[i].startswith('_'):
        cols.append(lines[i].split()[0])
        i += 1
    rows = []
    buf = []
    while i < len(lines):
        ln = lines[i]
        if ln.startswith('loop_') or ln.startswith('_') or ln.startswith('#') or ln.startswith('data_'):
            break
        if ln.startswith(';'):
            # multi-line text field
            txt = [ln[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(';'):
                txt.append(lines[i])
                i += 1
            buf.append(' '.join(txt).strip())
            i += 1
        else:
            buf.extend(shlex.split(ln, posix=True) if ("'" in ln or '"' in ln) else ln.split())
            i += 1
        while len(buf) >= len(cols):
            rows.append(buf[:len(cols)])
            buf = buf[len(cols):]
    return cols, rows, i


def read_mmcif(path):
    """Return (residues_by_chain, entity_seqs, chain_entity).

    residues_by_chain: {auth_asym_id: [residue dicts with extra 'label_seq' key]} (first model)
    entity_seqs: {entity_id: one-letter SEQRES string from entity_poly_seq}
    chain_entity: {auth_asym_id: entity_id}
    """
    with _open(path) as fh:
        lines = [l.rstrip('\n') for l in fh]
    tables = {}
    i = 0
    while i < len(lines):
        if lines[i].startswith('loop_'):
            cols, rows, i = _cif_loop(lines, i)
            if cols:
                cat = cols[0].split('.')[0]
                tables[cat] = (cols, rows)
        else:
            i += 1
    entity_seqs = {}
    if '_entity_poly_seq' in tables:
        cols, rows = tables['_entity_poly_seq']
        ci = {c.split('.')[1]: k for k, c in enumerate(cols)}
        tmp = {}
        for r in rows:
            ent, num, mon = r[ci['entity_id']], int(r[ci['num']]), r[ci['mon_id']]
            tmp.setdefault(ent, {})
            if num not in tmp[ent]:  # heterogeneity: keep first
                tmp[ent][num] = THREE2ONE.get(mon, 'X')
        for ent, d in tmp.items():
            entity_seqs[ent] = ''.join(d[k] for k in sorted(d))
    cols, rows = tables['_atom_site']
    ci = {c.split('.')[1]: k for k, c in enumerate(cols)}
    by_chain, chain_entity, index = {}, {}, {}
    first_model = None
    for r in rows:
        if r[ci['group_PDB']] not in ('ATOM', 'HETATM'):
            continue
        model = r[ci['pdbx_PDB_model_num']] if 'pdbx_PDB_model_num' in ci else '1'
        if first_model is None:
            first_model = model
        if model != first_model:
            continue
        resname = r[ci['label_comp_id']]
        if r[ci['group_PDB']] == 'HETATM' and resname not in MODIFIED_TO_STD:
            continue
        lseq = r[ci['label_seq_id']]
        if lseq in ('.', '?'):
            continue
        alt = r[ci['label_alt_id']] if 'label_alt_id' in ci else '.'
        chain = r[ci['auth_asym_id']]
        ent = r[ci['label_entity_id']]
        chain_entity[chain] = ent
        name = r[ci['label_atom_id']].strip('"')
        elem = r[ci['type_symbol']]
        xyz = np.array([float(r[ci['Cartn_x']]), float(r[ci['Cartn_y']]), float(r[ci['Cartn_z']])])
        b = float(r[ci['B_iso_or_equiv']]) if 'B_iso_or_equiv' in ci else 0.0
        key = (chain, int(lseq))
        if key not in index:
            res = {'chain': chain, 'resnum': int(r[ci['auth_seq_id']]),
                   'icode': '' if r[ci['pdbx_PDB_ins_code']] in ('?', '.') else r[ci['pdbx_PDB_ins_code']],
                   'resname': resname, 'label_seq': int(lseq), 'atoms': []}
            index[key] = res
            by_chain.setdefault(chain, []).append(res)
        res = index[key]
        if res['resname'] != resname:
            continue  # microheterogeneity: keep first residue type
        if any(a[0] == name for a in res['atoms']):
            continue
        res['atoms'].append((name, elem, xyz, b))
    return by_chain, entity_seqs, chain_entity


# ------------------------------------------------------------------ alignment

def seq_map(a, b):
    """Map positions of sequence a onto sequence b for near-identical sequences.

    Uses difflib identical blocks (autojunk off); equal-length unmatched stretches between
    two blocks are paired 1:1 (point substitutions). Returns list of (i, j) 0-based pairs."""
    import difflib
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    blocks = [blk for blk in sm.get_matching_blocks() if blk.size > 0]
    pairs = []
    prev = None
    for blk in blocks:
        if prev is not None:
            ga = blk.a - (prev.a + prev.size)
            gb = blk.b - (prev.b + prev.size)
            if ga == gb and ga > 0:
                pairs.extend((prev.a + prev.size + k, prev.b + prev.size + k) for k in range(ga))
        pairs.extend((blk.a + k, blk.b + k) for k in range(blk.size))
        prev = blk
    return pairs
