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
"""The organisers' published CASP12 results, per evaluation unit and group.    python datasets/casp12/build/public_results.py [--raw data/casp/raw12]

-> casp12_public.json, in the layout of datasets/casp16/casp16_public.json:
   {"about", "sources", "columns", "units": the units of the set (set.json), "all_units": every unit the organisers tabled,
    "groups": {three-digit code: {"name", "kind": "server" | "human", "units": {unit: [GDT_TS, null, null, GDT_HA, RMS_CA, NP]}}}}
The first three positions are GDT_TS, TM-score and lDDT as in the CASP16 file, so that the same reader code works; the
CASP12 tables give no TM-score and no lDDT (null). Model 1 of every group (lines T0xxxTSggg_1-Dk of summary/<unit>.txt);
a group whose number carries an "s" in the tables is a server.
Also prints the leading servers on the units of the set.
"""
import argparse
import glob
import html
import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(SET))
BASE = "https://predictioncenter.org/download_area/CASP12/SUMMARY_TABLES/"


def names(raw):
    s, out = open(os.path.join(raw, "groups.html"), errors="replace").read(), {}
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", s, flags=re.S):
        c = [html.unescape(re.sub(r"<[^>]+>", "", x)).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", r, flags=re.S)]
        if len(c) >= 2:
            for a, b in ((c[0], c[1]), (c[1], c[0])):
                if re.fullmatch(r"\d{3}", a) and b:
                    out[a] = b
                    break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "data", "casp", "raw12"))
    raw = ap.parse_args().raw
    name, groups, tabled = names(raw), {}, []
    for f in sorted(glob.glob(os.path.join(raw, "summary", "T0*-D*.txt"))):
        unit, header = os.path.basename(f)[:-4], None
        tabled.append(unit)
        for line in open(f):
            if line.startswith("#"):
                header = line[1:].split()
                continue
            p = line.split()
            if not p or not header:
                continue
            row = dict(zip(header, p[1:]))
            m = re.fullmatch(r"T0\d+TS(\d{3})_1-D\d+", row.get("Model", ""))
            if not m:
                continue
            num = lambda k: None if row.get(k, "N/A") == "N/A" else float(row[k])
            g = groups.setdefault(m.group(1), dict(name=name.get(m.group(1), "?"), kind="server" if row["GR#"].endswith("s") else "human", units={}))
            g["units"][unit] = [num("GDT_TS"), None, None, num("GDT_HA"), num("RMS_CA"), num("NP")]
    units = [u["unit"] for t in json.load(open(os.path.join(SET, "set.json")))["targets"] for u in t["units"]]
    out = dict(about="CASP12, public results of the organisers (predictioncenter.org): model 1 of every group on every evaluation unit they tabled; "
                     "per unit [GDT_TS (LGA, 0-100), TM-score (not published: null), lDDT (not published: null), GDT_HA, RMSD of CA atoms, residues evaluated]",
               sources=dict(tables=BASE + "<unit>.txt", groups="https://predictioncenter.org/casp12/docs.cgi?view=groupsbyname",
                            domains="https://predictioncenter.org/casp12/domains_summary.cgi"),
               columns=["gdt_ts", "tm", "lddt", "gdt_ha", "rms_ca", "np"], units=units, all_units=tabled, groups=dict(sorted(groups.items())))
    json.dump(out, open(os.path.join(SET, "casp12_public.json"), "w"), indent=0, separators=(",", ":"))
    full = [(statistics.mean(g["units"][u][0] for u in units), c, g["name"]) for c, g in groups.items() if g["kind"] == "server" and all(u in g["units"] for u in units)]
    print(f"{len(groups)} groups ({sum(1 for g in groups.values() if g['kind'] == 'server')} servers), {len(tabled)} units tabled, {len(units)} in the set; "
          f"{len(full)} servers with a first model for every unit of the set")
    for mean, c, n in sorted(full, reverse=True)[:8]:
        print(f"   {c}  {n:24s} {mean:.2f}")


if __name__ == "__main__":
    main()
