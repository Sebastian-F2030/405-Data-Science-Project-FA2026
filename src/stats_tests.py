"""Statistical tests. Each function returns a table; hypotheses are stated in HYPOTHESES."""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

HYPOTHESES = {
    "correlation": ("H0: the population correlation between the over-quota AVE (lagged k years) and the trade variable is 0. "
                    "H1: it is not 0. Pearson tests for a linear relationship; Spearman is a rank-based check."),
    "paired_t": ("H0: mean log import quantity is the same in the year before and the year of a large AVE change. "
                 "H1: the means differ. Paired t-test (same item, adjacent years)."),
    "wilcoxon": "Same hypotheses as the paired t-test, without assuming normal differences (n is small).",
    "ols": ("H0: the coefficient on AVE is 0 in a regression of log import quantity on AVE with item fixed effects. "
            "H1: the coefficient is not 0. HC3 robust standard errors."),
}
OUTCOMES = ["imp_qty_t", "imp_val_k", "exp_qty_t", "exp_val_k"]


def _corr(x, y):
    m = x.notna() & y.notna()
    if m.sum() < 4:
        return [np.nan] * 5
    r, p = stats.pearsonr(x[m], y[m])
    s, ps = stats.spearmanr(x[m], y[m])
    return [r, p, s, ps, int(m.sum())]


def correlation_table(panel, lags=(0, 1, 2)):
    rows = []
    for scope in ["Whole-milk cheese", "Processed cheese", "Pooled (item means removed, logs)"]:
        for lag in lags:
            for o in OUTCOMES:
                if scope.startswith("Pooled"):
                    d = panel.copy()
                    d["x"] = d.groupby("item").ave.shift(lag)
                    d["y"] = np.log(d[o])
                    d["x"] -= d.groupby("item").x.transform("mean")
                    d["y"] -= d.groupby("item").y.transform("mean")
                    r = _corr(d.x, d.y)
                else:
                    d = panel[panel["item"] == scope]
                    r = _corr(d.ave.shift(lag), d[o])
                rows.append([scope, lag, o] + r)
    return pd.DataFrame(rows, columns=["scope", "lag", "outcome", "pearson_r", "pearson_p", "spearman_rho", "spearman_p", "n"])


def mechanical_check(panel):
    rows = []
    for item, d in panel.groupby("item"):
        rows.append(dict(item=item,
                         corr_AVE_vs_inverse_unit_value=np.corrcoef(d.ave, 1 / d.imp_uv)[0, 1],
                         corr_logAVE_logImportQty=np.corrcoef(np.log(d.ave), d.l_imp_qty_t)[0, 1],
                         corr_logAVE_logImportValue=np.corrcoef(np.log(d.ave), d.l_imp_val_k)[0, 1]))
    return pd.DataFrame(rows)


def event_table(panel, threshold=0.03):
    """Years where the over-quota AVE changed by at least `threshold` (absolute) vs the prior year."""
    rows = []
    for _, e in panel[panel.d_ave.abs() >= threshold].iterrows():
        d = panel[panel["item"] == e["item"]].set_index("Year")
        b, a = d.loc[e.Year - 1], d.loc[e.Year]
        rows.append(dict(item=e["item"], year=int(e.Year), dAVE_pp=e.d_ave * 100,
                         AVE_before=b.ave * 100, AVE_after=a.ave * 100,
                         imp_qty_before=b.imp_qty_t, imp_qty_after=a.imp_qty_t,
                         imp_pct_change=(a.imp_qty_t / b.imp_qty_t - 1) * 100,
                         unit_value_before=b.imp_uv, unit_value_after=a.imp_uv,
                         exp_qty_before=b.exp_qty_t, exp_qty_after=a.exp_qty_t,
                         exp_pct_change=(a.exp_qty_t / b.exp_qty_t - 1) * 100))
    return pd.DataFrame(rows)


def paired_event_tests(ev):
    rows = []
    for label, b, a in [("imports", "imp_qty_before", "imp_qty_after"), ("exports", "exp_qty_before", "exp_qty_after")]:
        lb, la = np.log(ev[b]), np.log(ev[a])
        t = stats.ttest_rel(la, lb)
        w = stats.wilcoxon(la, lb)
        rows.append(dict(variable=label, n_events=len(ev), mean_pct_change=((ev[a] / ev[b] - 1) * 100).mean(),
                         t_stat=t.statistic, t_p=t.pvalue, wilcoxon_stat=w.statistic, wilcoxon_p=w.pvalue))
    return pd.DataFrame(rows)


def ols_models(panel):
    specs = [("log imports ~ AVE_t + item", "l_imp_qty_t ~ ave + C(item)", "ave"),
             ("log imports ~ AVE_t-1 + item", "l_imp_qty_t ~ ave_l1 + C(item)", "ave_l1"),
             ("log exports ~ AVE_t + item", "l_exp_qty_t ~ ave + C(item)", "ave")]
    rows = []
    for name, f, v in specs:
        m = smf.ols(f, data=panel).fit(cov_type="HC3")
        rows.append(dict(model=name, term=v, coef=m.params[v], std_err=m.bse[v], p_value=m.pvalues[v],
                         r_squared=m.rsquared, n=int(m.nobs)))
    for item in panel["item"].unique():
        d = panel[panel["item"] == item]
        for v, y in [("ave", "l_imp_qty_t"), ("ave_l1", "l_imp_qty_t")]:
            m = smf.ols(f"{y} ~ {v}", data=d).fit(cov_type="HC3")
            rows.append(dict(model=f"[{item}] {y} ~ {v}", term=v, coef=m.params[v], std_err=m.bse[v],
                             p_value=m.pvalues[v], r_squared=m.rsquared, n=int(m.nobs)))
    return pd.DataFrame(rows)
