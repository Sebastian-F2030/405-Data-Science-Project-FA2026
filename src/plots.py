"""Figure functions. Each returns a matplotlib Figure so they can be saved or shown in Streamlit."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL = {"Whole-milk cheese": "#257de0", "Processed cheese": "#f47230"}
ITEMS = ["Whole-milk cheese", "Processed cheese"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .6, "axes.axisbelow": True})


def fig_tariffs(panel):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for it, d in panel.groupby("item"):
        ax[0].plot(d.Year, d.nominal_adval_rate * 100, color=COL[it], lw=2, marker="o", ms=4, label=it)
        ax[1].plot(d.Year, d.ave_overquota * 100, color=COL[it], lw=2, marker="o", ms=4, label=it)
        ax[2].plot(d.Year, d.imp_uv, color=COL[it], lw=2, marker="o", ms=4, label=it)
    ax[0].set_title("Ad valorem rate, average of lines (%)", loc="left", fontsize=10); ax[0].set_ylim(0, 20)
    ax[1].set_title("Over-quota duty as AVE, average of lines (%)", loc="left", fontsize=10)
    ax[2].set_title("U.S. import unit value (USD/kg)", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=9, loc="lower right")
    for a in ax:
        a.set_xticks(range(2014, 2025, 2))
    fig.tight_layout()
    return fig


def fig_trade(panel):
    fig, ax = plt.subplots(2, 4, figsize=(14, 5.6))
    cols = [("imp_qty_t", "Imports, tonnes"), ("imp_val_k", "Imports, 1000 USD"),
            ("exp_qty_t", "Exports, tonnes"), ("exp_val_k", "Exports, 1000 USD")]
    for r, it in enumerate(ITEMS):
        d = panel[panel["item"] == it]
        for c, (v, t) in enumerate(cols):
            ax[r, c].plot(d.Year, d[v], color=COL[it], lw=2, marker="o", ms=4)
            ax[r, c].set_title(f"{it}: {t}", loc="left", fontsize=9)
            ax[r, c].set_xticks(range(2014, 2025, 2)); ax[r, c].tick_params(labelsize=8)
            ax[r, c].ticklabel_format(axis="y", style="plain")
    fig.tight_layout()
    return fig


def fig_scatter(panel):
    fig, ax = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for c, it in enumerate(ITEMS):
        d = panel[panel["item"] == it]
        ax[0, c].scatter(d.ave * 100, d.imp_qty_t, color=COL[it], s=36, zorder=3)
        for _, r in d.iterrows():
            ax[0, c].annotate(int(r.Year), (r.ave * 100, r.imp_qty_t), fontsize=7.5, xytext=(4, 3),
                              textcoords="offset points", color="#666666")
        ax[0, c].set_title(f"{it}: AVE vs import quantity", loc="left", fontsize=9.5)
        ax[0, c].set_xlabel("Over-quota AVE (%)"); ax[0, c].set_ylabel("Import tonnes")
        ax[1, c].scatter(d.imp_uv, d.ave * 100, color=COL[it], s=36, zorder=3)
        u = np.linspace(d.imp_uv.min() * .95, d.imp_uv.max() * 1.05, 100)
        ax[1, c].plot(u, d.avg_specific_usd_kg.iloc[0] / u * 100, color="#999999", lw=1, ls="--", zorder=1)
        ax[1, c].set_title("AVE = duty (USD/kg) / unit value (dashed: identity)", loc="left", fontsize=9.5)
        ax[1, c].set_xlabel("Import unit value (USD/kg)"); ax[1, c].set_ylabel("Over-quota AVE (%)")
    fig.tight_layout()
    return fig


def heatmap_matrix(panel):
    v = pd.DataFrame({"AVE": panel.ave, "AVE lag 1": panel.ave_l1, "log import qty": panel.l_imp_qty_t,
                      "log import value": panel.l_imp_val_k, "log import unit value": panel.l_imp_uv,
                      "log export qty": panel.l_exp_qty_t, "log export value": panel.l_exp_val_k})
    v = v - v.groupby(panel["item"]).transform("mean")
    return v.corr()


def fig_heatmap(panel):
    cm = heatmap_matrix(panel)
    fig, a = plt.subplots(figsize=(7.4, 6))
    im = a.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1); a.grid(False)
    a.set_xticks(range(len(cm))); a.set_xticklabels(cm.columns, rotation=40, ha="right", fontsize=8.5)
    a.set_yticks(range(len(cm))); a.set_yticklabels(cm.index, fontsize=8.5)
    for i in range(len(cm)):
        for j in range(len(cm)):
            a.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                   color="white" if abs(cm.values[i, j]) > .6 else "#191919")
    a.set_title("Correlation after removing item means", loc="left", fontsize=10)
    fig.colorbar(im, fraction=.04); fig.tight_layout()
    return fig


def fig_ml(preds):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    sel = preds[(preds.features.isin(["A: AVE_t, AVE_t-1, item", "-"]))]
    for c, it in enumerate(ITEMS):
        d = sel[sel["item"] == it]
        a = d[d.model == "Ridge"].sort_values("Year")
        ax[c].plot(a.Year, a.actual, color="#191919", lw=2, marker="o", ms=4, label="Actual")
        for m, col in [("Ridge", COL[it]), ("RandomForest", "#008a17"), ("Item mean (training years)", "#999999")]:
            x = d[d.model == m].sort_values("Year")
            ax[c].plot(x.Year, x.predicted, color=col, lw=1.6, ls="--", marker="s", ms=3.5, label=m)
        ax[c].set_title(f"{it}: held-out import quantity (t)", loc="left", fontsize=9.5)
        ax[c].ticklabel_format(axis="y", style="plain")
    ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig
