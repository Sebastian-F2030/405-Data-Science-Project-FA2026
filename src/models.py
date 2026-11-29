"""Models: baseline (ridge regression) and advanced (random forest) predicting import quantity.
Validation: expanding window, train on years < t, test on year t, for t = 2019..2024."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_SETS = {
    "A: AVE_t, AVE_t-1, item": ["ave", "ave_l1", "is_proc"],
    "B: AVE_t-1, item": ["ave_l1", "is_proc"],
}
TEST_YEARS = range(2019, 2025)


def prepare(panel):
    d = panel.dropna(subset=["ave_l1", "ave", "l_imp_qty_t"]).copy()
    d["is_proc"] = (d["item"] == "Processed cheese").astype(int)
    return d


def _make(name):
    if name == "Ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 2, 20)))
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0)


def _metrics(label, feats, model, yt, yp, items):
    yt, yp, items = map(np.array, (yt, yp, items))
    w = items == "Whole-milk cheese"
    return dict(features=feats, model=model, MAE_t=mean_absolute_error(yt, yp),
                RMSE_t=float(np.sqrt(mean_squared_error(yt, yp))), R2_pooled=r2_score(yt, yp),
                R2_whole_milk=r2_score(yt[w], yp[w]), R2_processed=r2_score(yt[~w], yp[~w]),
                MAPE_pct=float(np.mean(np.abs(yt - yp) / yt) * 100))


def evaluate(panel):
    d = prepare(panel)
    rows, preds = [], []
    for fname, F in FEATURE_SETS.items():
        for mname in ["Ridge", "RandomForest"]:
            yt, yp, it, yr = [], [], [], []
            for ty in TEST_YEARS:
                tr, te = d[d.Year < ty], d[d.Year == ty]
                te = te[te["item"].isin(tr["item"].unique())]  # an item with no training rows cannot be scored
                mdl = _make(mname).fit(tr[F], tr.l_imp_qty_t)
                yp += list(np.exp(mdl.predict(te[F])))
                yt += list(te.imp_qty_t); it += list(te["item"]); yr += list(te.Year)
            rows.append(_metrics("", fname, mname, yt, yp, it))
            preds.append(pd.DataFrame(dict(features=fname, model=mname, item=it, Year=yr, actual=yt, predicted=yp)))
    # reference models
    for bname in ["Naive (last year)", "Item mean (training years)"]:
        yt, yp, it, yr = [], [], [], []
        for ty in TEST_YEARS:
            tr, te = d[d.Year < ty], d[d.Year == ty]
            te = te[te["item"].isin(tr["item"].unique())]
            for _, r in te.iterrows():
                if bname.startswith("Naive"):
                    p = panel[(panel["item"] == r["item"]) & (panel.Year == ty - 1)].imp_qty_t.iloc[0]
                else:
                    p = np.exp(tr[tr["item"] == r["item"]].l_imp_qty_t.mean())
                yp.append(p); yt.append(r.imp_qty_t); it.append(r["item"]); yr.append(ty)
        rows.append(_metrics("", "-", bname, yt, yp, it))
        preds.append(pd.DataFrame(dict(features="-", model=bname, item=it, Year=yr, actual=yt, predicted=yp)))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def rf_importance(panel):
    d = prepare(panel)
    F = FEATURE_SETS["A: AVE_t, AVE_t-1, item"]
    rf = _make("RandomForest").fit(d[F], d.l_imp_qty_t)
    return pd.Series(rf.feature_importances_, index=F, name="importance")
