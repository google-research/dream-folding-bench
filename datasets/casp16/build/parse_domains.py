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
"""Parse predictioncenter.org domains_summary.cgi pages (saved HTML) into records.

The release date column is commented out in the HTML (<!---td>DATE</td--->) but present;
it is the date the target was released to predictors.
"""
import html
import re
import sys


def parse_domains_summary(path):
    t = open(path).read()
    t = t.replace('<!---td>', '<td>').replace('</td--->', '</td>')
    t = re.sub(r'<!--td>.*?</td-->', '', t)  # drop commented-out 'Type' col (CASP16)
    out = []
    for r in re.findall(r'<tr[^>]*>(.*?)</tr>', t, flags=re.S):
        cells = [re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', c))).strip()
                 for c in re.findall(r'<td[^>]*>(.*?)</td>', r, flags=re.S)]
        if len(cells) < 8 or not re.match(r'T\d', cells[1]):
            continue
        if len(cells) == 9:  # CASP15 layout has a 'Type' column
            _, target, tlen, typ, dom, dlen, cls, date, pdb = cells
        else:
            _, target, tlen, dom, dlen, cls, date, pdb = cells
            typ = None
        unit, rng = dom.split(':', 1)
        ranges = []
        for seg in rng.replace(' ', '').split(','):
            a, b = seg.split('-')
            ranges.append([int(a), int(b)])
        out.append(dict(unit=unit.strip(), target=target, target_length=int(tlen),
                        type=typ, ranges=ranges, domain_length=int(dlen),
                        classification=cls, release_date=date,
                        pdb=None if pdb == '-' else pdb))
    return out


if __name__ == '__main__':
    for r in parse_domains_summary(sys.argv[1]):
        print(r)
