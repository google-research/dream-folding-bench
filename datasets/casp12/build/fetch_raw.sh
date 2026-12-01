#!/bin/bash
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
# Download the predictioncenter.org inputs of the CASP12 set.    datasets/casp12/build/fetch_raw.sh [RAW]   (default data/casp/raw12)
# Then, for the references of the set as the repository has it (it takes --raw RAW where RAW is not the default):
#   python datasets/casp12/build/build_set.py               references/<unit>.pdb; the set itself is not written
# To build the set itself again, in this order (each prints what it did; each takes --raw RAW where RAW is not the default):
#   python datasets/casp12/build/find_pdb.py                PDB entries by sequence for targets without an official file or a named entry
#   python datasets/casp12/build/build_set.py --write-set   first pass: set.json and references with every candidate
#   python datasets/casp12/build/check_scorer.py --choose   which entry and chain reproduce the organisers' scores -> accepted_seqsearch.json
#   python datasets/casp12/build/build_set.py --write-set   the set with the accepted references only
#   python datasets/casp12/build/check_scorer.py            the scorer against the published scores, every unit -> check_scorer.tsv
#   python datasets/casp12/build/annotations.py             what the PDB says about each target's protein
#   python datasets/casp12/build/screening.py               screening.tsv, exclude_proposed.txt  (exclude.txt decides; then build_set.py --write-set again)
#   python datasets/casp12/build/public_results.py          casp12_public.json
set -euo pipefail
RAW=${1:-$(cd "$(dirname "$0")/../../.." && pwd)/data/casp/raw12}
mkdir -p "$RAW/summary" "$RAW/t0" "$RAW/dom" && cd "$RAW"
B=https://predictioncenter.org/download_area/CASP12
# get ADDRESS [NAME [SECONDS]]: a file is fetched beside its place (NAME.part) and gets its name when the transfer is
# complete; what is there is not fetched again. (Fetched under its own name, what a transfer that was cut left of an
# archive or of a result table was taken for the file by every later run: tar failed on the same half of the archive
# each time, and half a table was read as the table.)
get() {
    local name=${2:-$(basename "$1")}
    [ -s "$name" ] || { curl -sSfL --max-time "${3:-900}" -A "Mozilla/5.0" -o "$name.part" "$1" && mv "$name.part" "$name"; }
}
get $B/targets/casp12.seq.txt
get $B/targets/casp12.targets_T0.releaseDec022016.tgz
get $B/targets/casp12.domains_T0.releaseDec022016.tgz
get "https://predictioncenter.org/casp12/targetlist.cgi?type=csv" targetlist.csv
get "https://predictioncenter.org/casp12/domains_summary.cgi" domains_summary.html
get "https://predictioncenter.org/casp12/docs.cgi?view=groupsbyname" groups.html
tar xzf casp12.targets_T0.releaseDec022016.tgz -C t0
tar xzf casp12.domains_T0.releaseDec022016.tgz -C dom
# the organisers' result table of every evaluation unit
curl -sSfL --max-time 900 -A "Mozilla/5.0" "$B/SUMMARY_TABLES/" | grep -o 'href="T0[0-9]*-D[0-9]*\.txt"' | cut -d'"' -f2 | sort -u > summary/list.txt
( cd summary && while read -r f; do get "$B/SUMMARY_TABLES/$f" "$f" 120; done < list.txt )
echo "done: $RAW ($(ls summary/T0*-D*.txt | wc -l) result tables)"
