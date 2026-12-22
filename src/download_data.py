"""
Download the two datasets used in the paper into data/.

  data/Dataset 11000 Reviews.tsv  - RUSAD, UCI Machine Learning Repository (CC BY 4.0)
  data/rusa19.csv                 - RUSA-19 (Mahmood et al., 2020), all five domain sheets

Usage:  python src/download_data.py
"""
import csv
import hashlib
import io
import os
import re
import urllib.request
import zipfile
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(ROOT, "data")
UCI_URL = "https://archive.ics.uci.edu/static/public/854/roman+urdu+sentiment+analysis+dataset+(rusad).zip"
UCI_MD5 = "63dc77ad2c95557b96f1fd4f90e70434"
RUSA_URL = "https://raw.githubusercontent.com/slab-itu/rusa_19/master/Data.zip"
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def fetch(url):
    print("downloading", url)
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def xlsx_to_rows(data):
    """Read every sheet of an .xlsx file without openpyxl. First column = sheet file name."""
    z = zipfile.ZipFile(io.BytesIO(data))
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))

    def col(ref):
        n = 0
        for ch in re.match(r"[A-Z]+", ref).group():
            n = n * 26 + ord(ch) - 64
        return n - 1

    sheets = sorted((n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)),
                    key=lambda n: int(re.search(r"(\d+)", n.rsplit("/", 1)[1]).group()))
    rows = []
    for sheet in sheets:
        for r in ET.fromstring(z.read(sheet)).iter("{%s}row" % NS["m"]):
            vals = {}
            for c in r.findall("m:c", NS):
                v, t = c.find("m:v", NS), c.get("t")
                if t == "inlineStr":
                    txt = "".join(x.text or "" for x in c.iter("{%s}t" % NS["m"]))
                elif v is None:
                    continue
                elif t == "s":
                    txt = shared[int(v.text)]
                else:
                    txt = v.text
                vals[col(c.get("r"))] = txt
            if vals:
                rows.append([sheet.rsplit("/", 1)[1]] + [vals.get(i, "") for i in range(max(vals) + 1)])
    return rows


def main():
    os.makedirs(DATA, exist_ok=True)

    tsv = os.path.join(DATA, "Dataset 11000 Reviews.tsv")
    if not os.path.exists(tsv):
        z = zipfile.ZipFile(io.BytesIO(fetch(UCI_URL)))
        raw = z.read("Dataset 11000 Reviews.tsv")
        assert hashlib.md5(raw).hexdigest() == UCI_MD5, "RUSAD checksum mismatch"
        open(tsv, "wb").write(raw)
    print("ok:", tsv)

    out = os.path.join(DATA, "rusa19.csv")
    if not os.path.exists(out):
        z = zipfile.ZipFile(io.BytesIO(fetch(RUSA_URL)))
        rows = xlsx_to_rows(z.read("Data/Roman annotated data.xlsx"))
        with open(out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    print("ok:", out)


if __name__ == "__main__":
    main()
