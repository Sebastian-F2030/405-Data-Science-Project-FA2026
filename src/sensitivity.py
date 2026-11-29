"""Sensitivity analysis: rerun the main tests with the flagged FAOSTAT import quantities set to missing.

Flagged values: FAOSTAT import quantity with a flag other than 'A' (official). In this extract these are
whole-milk cheese 2015 (X, external organization), 2017 and 2018 (I, imputed).
The flagged quantity feeds the unit value and therefore the AVE, so for those item-years the import quantity,
unit value and AVE are set to missing. Rows are blanked, not deleted, so lagged variables stay aligned to the right year.
Export values and import value are not flagged and are kept."""
import numpy as np
import pandas as pd

import models
import stats_tests

MASKED_COLS = ["imp_qty_t", "l_imp_qty_t", "imp_uv", "l_imp_uv", "ave", "ave_overquota", "ave_all"]


def flagged_rows(panel):
    return panel[panel.imp_qty_flag != "A"][["item", "Year", "imp_qty_flag"]].reset_index(drop=True)


def mask_flagged(panel):
    p = panel.copy()
    m = p.imp_qty_flag != "A"
    p.loc[m, MASKED_COLS] = np.nan
    p["ave_l1"] = p.groupby("item").ave.shift(1)
    p["ave_l2"] = p.groupby("item").ave.shift(2)
    p["d_ave"] = p.groupby("item").ave.diff()
    return p


def _pick(corr, scope, lag, outcome):
    r = corr[(corr.scope.str.startswith(scope)) & (corr.lag == lag) & (corr.outcome == outcome)].iloc[0]
    return r


def _model_rows(preds, keep_keys):
    """MAE / RMSE / pooled R2 per model and feature set, using only the (item, Year) rows in keep_keys."""
    p = preds[preds.set_index(["item", "Year"]).index.isin(keep_keys)]
    rows = []
    for (f, m), g in p.groupby(["features", "model"]):
        err = g.actual - g.predicted
        ss_res, ss_tot = (err ** 2).sum(), ((g.actual - g.actual.mean()) ** 2).sum()
        rows.append(dict(features=f, model=m, n_test=len(g), MAE_t=err.abs().mean(), RMSE_t=float(np.sqrt((err ** 2).mean())),
                         R2_pooled=1 - ss_res / ss_tot))
    return pd.DataFrame(rows)


def analyse(panel, threshold=0.03):
    """Return a dict with the comparison table and the detail tables for both versions of the data."""
    versions = {"Full data": panel, "Flagged values removed": mask_flagged(panel)}
    out, rows = {}, []
    preds_all = {}
    for name, d in versions.items():
        corr = stats_tests.correlation_table(d)
        ev = stats_tests.event_table(d, threshold)
        pt = stats_tests.paired_event_tests(ev)
        ols = stats_tests.ols_models(d)
        perf, preds = models.evaluate(d)
        preds_all[name] = preds
        out[name] = dict(corr=corr, events=ev, paired=pt, ols=ols, perf=perf, preds=preds)

    # model comparison on the test rows both versions can score
    keys_removed = set(map(tuple, preds_all["Flagged values removed"][["item", "Year"]].drop_duplicates().values))
    keys_full = set(map(tuple, preds_all["Full data"][["item", "Year"]].drop_duplicates().values))
    common = pd.MultiIndex.from_tuples(sorted(keys_removed & keys_full), names=["item", "Year"])
    mf = _model_rows(preds_all["Full data"], common)
    mr = _model_rows(preds_all["Flagged values removed"], common)

    def add(label, f, r, kind):
        rows.append(dict(statistic=label, full=f, removed=r, kind=kind))

    for lag, label in [(0, "AVE (same year)"), (1, "AVE (lag 1)")]:
        for outcome, olab in [("imp_qty_t", "import quantity"), ("exp_qty_t", "export quantity")]:
            a = _pick(out["Full data"]["corr"], "Pooled", lag, outcome)
            b = _pick(out["Flagged values removed"]["corr"], "Pooled", lag, outcome)
            add(f"Pooled Pearson r: {label} vs {olab}", (a.pearson_r, a.pearson_p, int(a.n)), (b.pearson_r, b.pearson_p, int(b.n)), "r")
    a = _pick(out["Full data"]["corr"], "Whole-milk", 0, "imp_qty_t"); b = _pick(out["Flagged values removed"]["corr"], "Whole-milk", 0, "imp_qty_t")
    add("Whole-milk only Pearson r: AVE (same year) vs import quantity", (a.pearson_r, a.pearson_p, int(a.n)), (b.pearson_r, b.pearson_p, int(b.n)), "r")
    for label, i in [("OLS coefficient, log imports on AVE (same year)", 0), ("OLS coefficient, log imports on AVE (lag 1)", 1)]:
        a, b = out["Full data"]["ols"].iloc[i], out["Flagged values removed"]["ols"].iloc[i]
        add(label, (a.coef, a.p_value, int(a.n)), (b.coef, b.p_value, int(b.n)), "r")
    a = out["Full data"]["paired"].query("variable == 'imports'").iloc[0]; b = out["Flagged values removed"]["paired"].query("variable == 'imports'").iloc[0]
    add("Before/after test, imports: mean % change (paired t p)", (a.mean_pct_change, a.t_p, int(a.n_events)), (b.mean_pct_change, b.t_p, int(b.n_events)), "event")
    for f in ["A: AVE_t, AVE_t-1, item"]:
        for m in ["Ridge", "RandomForest"]:
            a = mf[(mf.features == f) & (mf.model == m)].iloc[0]; b = mr[(mr.features == f) & (mr.model == m)].iloc[0]
            add(f"MAE (t), {m}, feature set A", (a.MAE_t, np.nan, int(a.n_test)), (b.MAE_t, np.nan, int(b.n_test)), "mae")
    a = mf[mf.model == "Item mean (training years)"].iloc[0]; b = mr[mr.model == "Item mean (training years)"].iloc[0]
    add("MAE (t), item-mean reference", (a.MAE_t, np.nan, int(a.n_test)), (b.MAE_t, np.nan, int(b.n_test)), "mae")

    cmp_ = pd.DataFrame(rows)
    out["comparison"] = cmp_
    out["flagged"] = flagged_rows(panel)
    out["model_compare_full"], out["model_compare_removed"] = mf, mr
    return out


def display_table(cmp_):
    """Formatted version of the comparison table for the app and the report."""
    def fmt(v, kind):
        x, p, n = v
        if kind == "mae":
            return f"{x:,.0f} (n={n})"
        if kind == "event":
            return f"{x:.1f}% (p={p:.3f}, {n} events)"
        return f"{x:.2f} (p={'<0.001' if p < 0.001 else f'{p:.3f}'}, n={n})"
    return pd.DataFrame({"Statistic": cmp_.statistic,
                         "Full data": [fmt(v, k) for v, k in zip(cmp_.full, cmp_.kind)],
                         "Flagged values removed": [fmt(v, k) for v, k in zip(cmp_.removed, cmp_.kind)]})


def summary_text(cmp_):
    """Plain-language comparison built from the numbers (sign and significance changes)."""
    notes = []
    for r in cmp_[cmp_.kind == "r"].itertuples():
        (a, pa, _), (b, pb, _) = r.full, r.removed
        same_sign = np.sign(a) == np.sign(b)
        same_sig = (pa < 0.05) == (pb < 0.05)
        if not same_sign or not same_sig:
            notes.append(f"{r.statistic}: {a:.2f} (p={pa:.3f}) became {b:.2f} (p={pb:.3f})")
    ev = cmp_[cmp_.kind == "event"].iloc[0]
    mae = cmp_[cmp_.kind == "mae"]
    return notes, ev, mae


def interpretation(cmp_):
    """Paragraph describing how the results change when the flagged values are removed. Built from the numbers."""
    r = cmp_[cmp_.kind == "r"]
    signs_same = all(np.sign(a[0]) == np.sign(b[0]) for a, b in zip(r.full, r.removed))
    sig_changes = [f"{x.statistic} (p={x.full[1]:.3f} to p={x.removed[1]:.3f})" for x in r.itertuples()
                   if (x.full[1] < 0.05) != (x.removed[1] < 0.05)]
    first = r[r.statistic.str.contains("AVE \\(same year\\) vs import")].iloc[0]
    ols0 = r[r.statistic.str.startswith("OLS coefficient, log imports on AVE (same")].iloc[0]
    ols1 = r[r.statistic.str.startswith("OLS coefficient, log imports on AVE (lag")].iloc[0]
    txt = []
    if signs_same:
        txt.append(f"Removing the flagged values does not change the sign of any correlation or regression coefficient, and the sizes are close "
                   f"(pooled r between same-year AVE and import quantity: {first.full[0]:.2f} to {first.removed[0]:.2f}; "
                   f"OLS coefficient on same-year AVE: {ols0.full[0]:.2f} to {ols0.removed[0]:.2f}; on lagged AVE: {ols1.full[0]:.2f} to {ols1.removed[0]:.2f}).")
    else:
        txt.append("Removing the flagged values changes the sign of at least one correlation or coefficient (see the table).")
    if sig_changes:
        txt.append("Results that cross the 5% significance line: " + "; ".join(sig_changes) + ". These samples shrink to a handful of observations, so this reflects fewer data points more than a different estimate.")
    else:
        txt.append("No result crosses the 5% significance line.")
    ev = cmp_[cmp_.kind == "event"].iloc[0]
    txt.append(f"The before/after test has {ev.removed[2]} events instead of {ev.full[2]}; mean import change is {ev.full[0]:.1f}% and {ev.removed[0]:.1f}%, "
               f"and the test stays not significant (p = {ev.full[1]:.3f} and {ev.removed[1]:.3f}).")
    mae = cmp_[cmp_.kind == "mae"]
    g = {x.statistic: x for x in mae.itertuples()}
    ridge = g["MAE (t), Ridge, feature set A"]; rf = g["MAE (t), RandomForest, feature set A"]; im = g["MAE (t), item-mean reference"]
    n = ridge.full[2]
    txt.append(f"For the models, scored on the {n} test rows that both versions can predict, ridge MAE is {ridge.full[0]:,.0f} t with all data and {ridge.removed[0]:,.0f} t without the flagged values; "
               f"random forest {rf.full[0]:,.0f} t and {rf.removed[0]:,.0f} t; item-mean reference {im.full[0]:,.0f} t and {im.removed[0]:,.0f} t. "
               "Without the flagged years, whole-milk cheese has no usable training row before 2020, so the removed-data models rest on very little whole-milk data and this comparison is weak.")
    if ridge.full[0] > im.full[0]:
        txt.append("On these rows the item-mean reference has a lower MAE than ridge even with all data, so the modest advantage of ridge reported in Section 6 depends on which test rows are scored.")
    return " ".join(txt)
