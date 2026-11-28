"""Data preparation: clean tariff lines and FAOSTAT trade data, compute AVE, build the item-year panel.

Usage: python src/data_prep.py   (writes to data/processed/)

AVE of a per-kg duty:
    unit value (USD/kg) = import value (1000 USD) / import quantity (t)
    AVE = specific duty (USD/kg) / unit value (USD/kg)
Ad valorem lines use the rate as is. Item-year rate = simple average of line AVEs.
"""
import os, re
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
PROC = os.path.join(HERE, "..", "data", "processed")

ITEM_MAP = {"Cheese from whole cow milk": "Whole-milk cheese", "Processed cheese": "Processed cheese"}

def parse_rate(text):
    """Parse the HTS general text rate into (type, ad valorem share, specific USD/kg).
    The text column is used because the numeric rate columns are truncated in older files."""
    t = str(text).strip()
    if t.lower() == "free":
        return "free", 0.0, 0.0
    m = re.fullmatch(r"\$([\d.]+)/kg", t)
    if m:
        return "specific", 0.0, float(m.group(1))
    m = re.fullmatch(r"([\d.]+)%", t)
    if m:
        return "adval", float(m.group(1)) / 100, 0.0
    return "other", np.nan, np.nan

def classify(row):
    desc = str(row.brief_description).lower()
    if row.rtype == "specific":
        return "over-quota (specific $/kg)"
    if re.search(r"subject to|subj\.? to|subj to", desc) and not re.search(r"not subj|not descr|not subject", desc):
        return "quota-subject ad valorem (in-quota)"
    return "non-quota ad valorem/free"

def load_fao():
    f = pd.read_csv(os.path.join(RAW, "faostat_tcl_us_cheese_2014_2024.csv"))
    w = f.pivot_table(index=["Item", "Year"], columns="Element", values="Value").reset_index()
    w.columns.name = None
    w = w.rename(columns={"Import quantity": "imp_qty_t", "Import value": "imp_val_k",
                          "Export quantity": "exp_qty_t", "Export value": "exp_val_k"})
    w["item"] = w.Item.map(ITEM_MAP)
    w["imp_uv"] = w.imp_val_k / w.imp_qty_t   # USD/kg
    w["exp_uv"] = w.exp_val_k / w.exp_qty_t
    flags = (f[f.Element == "Import quantity"].pivot_table(index=["Item", "Year"], values="Flag",
             aggfunc="first").reset_index().rename(columns={"Flag": "imp_qty_flag"}))
    w = w.merge(flags, on=["Item", "Year"], how="left")
    return w.drop(columns="Item")

def load_lines(fao):
    d = pd.read_csv(os.path.join(RAW, "usitc_hts_0406_cheese_lines_2014_2024.csv"), dtype={"hts8": str})
    p = d.mfn_text_rate.map(parse_rate)
    d["rtype"] = [x[0] for x in p]; d["adv"] = [x[1] for x in p]; d["spec"] = [x[2] for x in p]
    d["quota_class"] = d.apply(classify, axis=1)
    d["item"] = np.where(d.hts8.str[:6] == "040630", "Processed cheese", "Whole-milk cheese")
    d = d.merge(fao[["item", "Year", "imp_uv"]].rename(columns={"Year": "year"}), on=["item", "year"], how="left")
    d["ave"] = d.adv + d.spec / d.imp_uv
    return d

def build_panel(lines, fao):
    g = lines.groupby(["item", "year"])
    agg = pd.DataFrame({
        "n_lines": g.size(),
        "ave_all": g.ave.mean(),
        "ave_overquota": lines[lines.rtype == "specific"].groupby(["item", "year"]).ave.mean(),
        "ave_inquota": lines[lines.quota_class.str.startswith("quota-subject")].groupby(["item", "year"]).ave.mean(),
        "nominal_adval_rate": lines[lines.rtype != "specific"].groupby(["item", "year"]).adv.mean(),
        "avg_specific_usd_kg": lines[lines.rtype == "specific"].groupby(["item", "year"]).spec.mean(),
    }).reset_index().rename(columns={"year": "Year"})
    p = fao.merge(agg, on=["item", "Year"]).sort_values(["item", "Year"]).reset_index(drop=True)
    for c in ["imp_qty_t", "imp_val_k", "exp_qty_t", "exp_val_k", "imp_uv", "exp_uv"]:
        p["l_" + c] = np.log(p[c])
    p["ave"] = p.ave_overquota
    p["ave_l1"] = p.groupby("item").ave.shift(1)
    p["ave_l2"] = p.groupby("item").ave.shift(2)
    p["d_ave"] = p.groupby("item").ave.diff()
    return p

def main():
    os.makedirs(PROC, exist_ok=True)
    fao = load_fao()
    lines = load_lines(fao)
    panel = build_panel(lines, fao)
    lines.to_csv(os.path.join(PROC, "tariff_lines_with_ave.csv"), index=False)
    panel.to_csv(os.path.join(PROC, "panel_item_year.csv"), index=False)
    print("lines:", lines.shape, "| panel:", panel.shape)

if __name__ == "__main__":
    main()
