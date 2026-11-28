"""Extract HTS 0406 (cheese) lines from the yearly USITC tariff database files.
Writes data/raw/usitc_hts_0406_cheese_lines_2014_2024.csv.
The full yearly files are large and are not stored in the repo.
Usage: python src/extract_hts.py <folder>
Expected layout: <folder>/2014/*.txt ... <folder>/2024/*.txt
"""
import sys, glob, os
import pandas as pd

def main(root):
    frames = []
    for y in range(2014, 2025):
        f = glob.glob(os.path.join(root, str(y), "*.txt"))[0]
        with open(f, encoding="latin-1") as fh:
            head = fh.readline()
        sep = "|" if head.count("|") > head.count(",") else ","
        df = pd.read_csv(f, sep=sep, dtype=str, encoding="latin-1", low_memory=False)
        df["hts8"] = df["hts8"].str.strip().str.zfill(8)
        c = df[df.hts8.str.startswith("0406")].copy()
        c["year"] = y
        c["source_file"] = os.path.basename(f)
        frames.append(c)
    d = pd.concat(frames).drop_duplicates(["year", "hts8"], keep="first")  # 2020 file has duplicate lines (mid-year effective dates)
    keep = ["year","hts8","brief_description","mfn_text_rate","mfn_rate_type_code",
            "quantity_1_code","begin_effect_date","end_effective_date","source_file"]
    out = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "usitc_hts_0406_cheese_lines_2014_2024.csv")
    d[keep].to_csv(out, index=False)
    print("wrote", out, len(d))

if __name__ == "__main__":
    main(sys.argv[1])
