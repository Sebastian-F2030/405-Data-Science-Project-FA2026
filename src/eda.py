"""EDA helpers: missing values, descriptive statistics, group-by summaries, outlier flags.
No observations are dropped. Outliers are flagged and kept (see outlier_flags)."""
import numpy as np
import pandas as pd

TRADE_COLS = ["imp_qty_t", "imp_val_k", "exp_qty_t", "exp_val_k", "imp_uv", "exp_uv"]
TARIFF_COLS = ["nominal_adval_rate", "ave_inquota", "ave_overquota", "ave_all"]


def missing_summary(df):
    out = df.isna().sum().rename("n_missing").to_frame()
    out["pct_missing"] = out.n_missing / len(df) * 100
    return out[out.n_missing > 0] if (out.n_missing > 0).any() else out.head(0)


def descriptive(panel, cols=None):
    cols = cols or (TRADE_COLS + TARIFF_COLS)
    return panel.groupby("item")[cols].describe().T.round(3)


def group_summary(panel):
    """Mean/std/min/max by item, and period means (2014-2018 vs 2019-2024)."""
    p = panel.copy()
    p["period"] = np.where(p.Year <= 2018, "2014-2018", "2019-2024")
    g = p.groupby(["item", "period"])[["imp_qty_t", "imp_val_k", "exp_qty_t", "exp_val_k", "imp_uv", "ave_overquota"]].mean()
    return g.round(3)


def tariff_line_summary(lines, year=2024):
    """Line counts and mean duty by quota class for one year."""
    x = lines[lines.year == year]
    return (x.groupby(["item", "quota_class"])
              .agg(n_lines=("hts8", "size"), mean_ad_valorem=("adv", "mean"), mean_specific_usd_kg=("spec", "mean"))
              .round(4))


def rate_changes(lines):
    """Number of tariff lines whose general text rate differs between any two years."""
    pv = lines.pivot_table(index="hts8", columns="year", values="mfn_text_rate", aggfunc="first")
    return int((pv.nunique(axis=1) > 1).sum()), len(pv)


def outlier_flags(panel, cols=("imp_qty_t", "imp_val_k", "exp_qty_t", "exp_val_k", "imp_uv", "ave_overquota")):
    """Flag values outside 1.5*IQR of the item's own series and |z| > 2. Observations are kept."""
    rows = []
    for item, d in panel.groupby("item"):
        for c in cols:
            x = d[c]
            q1, q3 = x.quantile(.25), x.quantile(.75)
            iqr = q3 - q1
            z = (x - x.mean()) / x.std()
            for i in d.index:
                iqr_flag = bool(x[i] < q1 - 1.5 * iqr or x[i] > q3 + 1.5 * iqr)
                z_flag = bool(abs(z[i]) > 2)
                if iqr_flag or z_flag:
                    rows.append(dict(item=item, Year=int(d.Year[i]), variable=c, value=x[i],
                                     z_score=round(z[i], 2), iqr_rule=iqr_flag, z_rule=z_flag,
                                     fao_import_qty_flag=d.imp_qty_flag[i]))
    return pd.DataFrame(rows)


def data_quality_notes(panel):
    """FAOSTAT flags on import quantity other than 'A' (official)."""
    x = panel[panel.imp_qty_flag != "A"][["item", "Year", "imp_qty_t", "imp_qty_flag"]]
    return x.reset_index(drop=True)
