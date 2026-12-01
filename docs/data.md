# The data

What a session can search is part of the test. The data are the same for every agent program, model and run; a result
of the open-book setting is a result with exactly these data, and other data make another benchmark.

| setting | what a session is given | what the machine needs |
|---|---|---|
| `closed-book` | nothing: no database, no search program | nothing of this page |
| `sequence-only` | the dataset's sequence databases under `seqdb/`, the search programs; `pdb/` is empty | the sequence databases |
| `open-book` | the same, and under `pdb/` the Protein Data Bank as released before its target's release date | the sequence databases and the dated PDB views |

The search programs (HH-suite, MMseqs2; HMMER as the Python package pyhmmer) are in the image (`docker/README.md`).

Why these versions: everything is older than the targets. The sequence databases of CASP16 (2024) are of 2019 to 2023,
those of CASP12 (2016) of February and April 2016, before the first target of May 2016; and the PDB a session sees ends
the day before its own target was released. So nothing a session can search contains the answer. What the model itself
remembers from its training is outside this control.

## The parts, with sizes

| part | version | size on disk | made by |
|---|---|---|---|
| PDB mirror | the wwPDB archive, structure files in PDBx/mmCIF as distributed | 88 GB, 263,000 files (November 2026; it grows) | `scripts/data/mirror_pdb.py`, `scripts/data/pdb_release_dates.py` |
| dated PDB views, CASP16 | 33 dates, 2024-05-01 to 2024-08-01 | 11 GB of text files; the structure files are hard links to the mirror | `scripts/data/make_pdb_views.py --dataset casp16` |
| dated PDB views, CASP12 | 30 dates, 2016-05-04 to 2016-07-12 | 4 GB of text files; links as above | `scripts/data/make_pdb_views.py --dataset casp12` |
| UniRef30 (CASP16) | 2023_02 | 280.5 GB (archive 71 GB) | `scripts/data/get_seqdb.py --dataset casp16` |
| BFD (CASP16) | `bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt`, March 2019 | 1,903 GB (archive 292 GB) | the same |
| MGnify (CASP16) | protein clusters 2022_05, 623,796,864 sequences | 128.6 GB (archive 73 GB) | the same |
| uniprot20 (CASP12) | 2016_02 (26 February 2016) | 40.8 GB (archive 11.9 GB) | `scripts/data/get_seqdb.py --dataset casp12` |
| UniRef90 (CASP12) | of UniProt release 2016_04 (13 April 2016), 41,188,056 sequences | 16.2 GB (archive 48.3 GB) | the same |

Together: CASP16 open-book 2.31 TB of sequence databases (2.75 TB while the archives are kept) and about 100 GB for the
PDB; CASP12 open-book 57 GB of sequence databases (117 GB with the archives) and the same PDB mirror. Both datasets share
one mirror. `scripts/data/seqdb.json` lists every file of every sequence database with its size in bytes and its
SHA-256; `scripts/data/get_seqdb.py --list` prints the addresses.

## Where the data must be

One directory, `DFB_DATA` (default `/data`), in this layout, and nothing needs to be set:

```
<DFB_DATA>/
  pdb_archive/                          the mirror and its two tables (only the scripts read it; no session sees it)
    mmCIF/<xx>/<id>.cif.gz              <xx> = 2nd and 3rd character of the entry id
    release_dates.tsv                   entry id <tab> day of first release <tab> day of deposition
    pdb_seqres.txt.gz                   the wwPDB's file of the sequences of all chains
    current_file_holdings.json.gz       the wwPDB's list of the entries the archive holds
  pdb_views/<YYYY-MM-DD>/               one view per release date of a dataset's targets          (setting PDB_VIEWS)
    mmCIF/<xx>/<id>.cif.gz              hard links to the mirror's files: the entries released BEFORE that date
    entries.tsv                         entry id <tab> release date <tab> mmCIF/<xx>/<id>.cif.gz
    pdb_seqres.fasta                    every protein chain of these entries:  >1abc_A released:YYYY-MM-DD length:N
    pdb_seqres_nr.fasta                 identical sequences merged:  >1abc_A n:K chains:1abc_A,2xyz_B,...
    README.txt                          what the agent is pointed to (task text: "`pdb/README.txt` describes the files")
  seqdb/UniRef30_2023_02/               UniRef30_2023_02_{a3m,hhm,cs219}.{ffdata,ffindex}, UniRef30_2023_02.md5sums   (SEQDB_UNIREF30)
  seqdb/bfd/                            bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt_{a3m,hhm,cs219}.{ffdata,ffindex}   (SEQDB_BFD)
  seqdb/mgnify/                         mgy_clusters_2022_05.fa                                                       (SEQDB_MGNIFY)
  seqdb/uniprot20_2016_02/              uniprot20_2016_02_{a3m,hhm,cs219}.{ffdata,ffindex} and the older-format files of the archive   (SEQDB_UNIPROT20)
  seqdb/uniref90_2016_04/               uniref90_2016_04.fasta, README, uniref90.release_note, COUNT                  (SEQDB_UNIREF90_2016)
  downloads/                            the archives, kept until you delete them
```

A part that is somewhere else is named by its setting, in `machine.json` or the environment (`machine.example.json`):
`PDB_VIEWS`, and one setting per sequence database (the names in brackets above; a dataset's `dataset.json` says which
databases it has and under which setting). `./dfb doctor -d casp16` prints the places in use. In a session the databases
appear as `seqdb/<name>/` and the view of the session's target as `pdb/`; `./dfb --docker` mounts them at
`/data/pdb_views` and `/data/seqdb/<name>`.

The views and the mirror must be on one file system for the links (else the files are copied: about 70 GB for each
view of 2024). No session can read the mirror or another date's view: its sandbox opens only its own view.

## Getting the data

Everything below is done with the account that will run the benchmark, or checked for it afterwards.

### 1. The sequence databases

```
scripts/data/get_seqdb.py --dataset casp16 --dry-run       # what would be fetched, where it goes, whether the disk holds all of it together
scripts/data/get_seqdb.py --dataset casp16                 # UniRef30 2023_02, BFD, MGnify 2022_05
scripts/data/get_seqdb.py --dataset casp12                 # uniprot20 2016_02, UniRef90 2016_04
```

For each database: download the archive (a broken download goes on where it stopped), check its size (and SHA-256 where
recorded), unpack it under the file names above, make every file readable by every user, and check the size of every
file against `scripts/data/seqdb.json` (`--checksums`: also the SHA-256, which takes hours for the BFD). A database that
is complete is left alone, so the command can be repeated. Archives are kept unless `--delete-archives` is given.
The room is reckoned for all databases of a command before the first is fetched: one that will not fit beside those
before it is named at once, and the others are fetched. The table has no exact size for the archive of UniRef30 (the
server is asked for it; 71 GB are counted for the room): if an archive of that kind cannot be unpacked, the command says
so and names the file to remove.

| database | downloaded from |
|---|---|
| UniRef30 2023_02 | `https://wwwuser.gwdg.de/~compbiol/uniclust/2023_02/UniRef30_2023_02_hhsuite.tar.gz` |
| BFD | `https://storage.googleapis.com/alphafold-databases/casp14_versions/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt.tar.gz` |
| MGnify 2022_05 | `https://ftp.ebi.ac.uk/pub/databases/metagenomics/peptide_database/2022_05/mgy_clusters.fa.gz` (the same file: `https://storage.googleapis.com/alphafold-databases/v2.3/mgy_clusters_2022_05.fa.gz`) |
| uniprot20 2016_02 | `https://wwwuser.gwdg.de/~compbiol/data/hhsuite/databases/hhsuite_dbs/old-releases/uniprot20_2016_02.tgz` (SHA-256 `0cf2241e518bb06769e63dc611494a222af4062e27f938bc7d60c2ee0f8cbb66`) |
| UniRef90 2016_04 | `https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2016_04/uniref/uniref2016_04.tar.gz` |

UniRef90 2016_04 is not a download as such: the archive of that UniProt release holds the three UniRef databases as
XML and no FASTA file. The script takes the representative sequence of every UniRef90 cluster out of the XML
(`>UniRef90_<id> <cluster name>`, the sequence lines as they stand in the XML), in one pass over the archive; the
commands are written out at the top of `get_seqdb.py`. Run on the archive of the published results, it gives the
published file (same SHA-256) in nine minutes on eight threads. The UniProt server is slow per connection:
`--parts 16` fetches the 48 GB in 16 pieces at a time. A download in pieces that was interrupted goes on with the same
number of pieces; given another number, it starts its pieces anew.

`scripts/data/get_seqdb.py --check-remote --dataset casp16` asks each server for the size of its file and fetches
nothing: a quick look at whether the addresses still serve the recorded files.

### 2. The PDB: mirror, release dates, views

```
scripts/data/mirror_pdb.py                      # the structure files of the whole archive, by rsync from the wwPDB sites: 88 GB, some hours
scripts/data/pdb_release_dates.py               # the day every entry was first released, and the sequences of all chains: minutes
scripts/data/make_pdb_views.py --dataset casp16 # the 33 views of CASP16      (--dry-run: count, write nothing)
scripts/data/make_pdb_views.py --dataset casp12 # the 30 views of CASP12
```

The rule of a view, the same for every entry and with no knowledge of any target: an entry is in the view of date D
if and only if its first release is known, is EARLIER than D, and its file is in the mirror. The structure of a target
released on D is therefore not in its own view, nor anything released that day or later. The first release is the
`initial_release_date` of the RCSB data service, which later revisions of an entry do not change. A chain is listed in
the two sequence files if its entry is in the view, it is a protein, has 20 residues or more, and at least 80 % of them
are standard amino acids. The structure files are the archive's own, unmodified.

The dates of a view come from the dataset (`set.json`: each target's `release_date`), so a dataset of your own gets its
views the same way: `--dataset path/to/dataset`. A view that exists is left alone. Views can also be cut from a
complete view instead of the archive (`--from-view DIR`): useful on a machine that was given views but no mirror. A view
gives the view of every date up to its own, so the latest view of a dataset gives all of them.

A mirror that did not finish gives no views: where more than a hundredth of the entries released before a date (and
more than 100) have a release date and no file, `make_pdb_views.py` ends and says so (`mirror_pdb.py` again fetches
what is missing; `--incomplete` makes the views from what is there, and `check_data.py` then reports them).

### 3. Check, with the account that runs the sessions

```
scripts/data/check_data.py --dataset casp16                       # every file a session is given: there? the published size? readable?
scripts/data/check_data.py --dataset casp16 --uid 1001:1001       # the same for another account (the --user of a container)
scripts/data/check_data.py --dataset casp16 --thorough            # every structure file of every view, files its list does not name, the list by checksum
./dfb doctor -d casp16                                            # the short answer, with everything else a run needs
```

## Every file must be readable by the account that runs the sessions

A session runs under the account that started the run and reads the data directly. Four files of the BFD unpack from their
archive readable by their owner only (`-rw-------`). Where runs were started under another account, the searches of the
BFD failed, nothing stopped, and the sessions went on without that database: twelve runs were lost before it was
seen. `get_seqdb.py` therefore sets the modes after unpacking, the view and mirror scripts make what they create
readable whatever the umask, and `check_data.py` opens every file as the account in question, or works the answer
out from the permission bits for another one (`--uid`). After moving or copying data by other means, run it again; the
remedy is `chmod -R a+rX` on the data directory.

Two more things a session cannot read although the files are there: a directory above the data that others cannot
enter (a home directory with mode 750; one they may pass through without listing it, mode 711, is no barrier), and a
symbolic link that leads out of a database's directory or a view. The sandbox of a session opens the directory it is
given, not the place a link points to. `check_data.py` reports both.

## Fidelity: is it the same data as the published results?

* **Sequence databases: yes, bit for bit**, if `check_data.py --checksums` passes. They are fixed public files; the
  table holds the SHA-256 of the copies the published results used.
* **PDB views: nearly.** The views of the published results were cut from the archive as it stood in November 2026.
  The archive changes: entries are withdrawn (they are then in no view, whenever they were released), and files are
  revised in place. A view made later holds the same entries less the ones withdrawn since, and some files in a newer
  revision. `scripts/data/pdb_views_published.tsv` records, for each of the 63 dates, the number of entries, chains and
  distinct sequences of the published view, its newest entry, and the SHA-256 of its `entries.tsv`;
  `check_data.py` puts your views beside it. A view within one entry in a hundred of the published one, or with other
  chains, is a `note`, not an error: the rule of the view is what defines the setting, and the archive withdraws few
  entries. Three things are errors (`DIFFERS`): fewer than 99 % of the published entries (the view was cut from a
  mirror that was not complete, and its sessions would search a part of the PDB), more than 101 % of them (a view made
  later gains next to none), and an entry released on or after the view's own date. With `--thorough`, a file that
  lies in a view and is not in its list is an error too.
* The view script was checked against the published views: from the same mirror and tables it writes `entries.tsv`,
  both sequence files and `README.txt` of four dates (2016-05-04, 2016-07-12, 2024-05-30, 2024-08-01) identical, byte
  for byte, to the published ones.

## Many machines

The data are read-only. Put them on one disk and attach it read-only to every machine, or copy the tree with a tool
that keeps hard links (`rsync -aH`, `cp -a`): copied without them, 33 views take 33 times the space. Views for a
machine that has no mirror: copy the latest view whole, then cut the others from it on that machine
(`make_pdb_views.py --dataset casp16 --from-view <PDB_VIEWS>/2024-08-01`), which links instead of copying. Make the
files readable by all; otherwise the sessions of every machine must run under the account, by its number, that owns
the files.

## Terms

The data are not part of this repository and are not ours: the terms of the wwPDB, of UniProt (UniRef), of the BFD, of
MGnify and of the HH-suite databases apply to them. Read them at their sites before you redistribute copies.
