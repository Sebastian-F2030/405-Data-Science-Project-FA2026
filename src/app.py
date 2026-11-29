"""Streamlit report: U.S. cheese tariffs and cheese trade, 2014-2024.
Usage: streamlit run src/app.py   (run src/data_prep.py first)"""
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data_prep, eda, llm, models, plots, sensitivity, stats_tests  # noqa: E402

PROC = os.path.join(HERE, "..", "data", "processed")
ITEMS = ["Whole-milk cheese", "Processed cheese"]

st.set_page_config(page_title="U.S. Cheese Tariffs and Trade", layout="wide")


@st.cache_data
def load():
    if not os.path.exists(os.path.join(PROC, "panel_item_year.csv")):
        data_prep.main()
    panel = pd.read_csv(os.path.join(PROC, "panel_item_year.csv"))
    lines = pd.read_csv(os.path.join(PROC, "tariff_lines_with_ave.csv"), dtype={"hts8": str})
    return panel, lines


@st.cache_data
def run_models(panel):
    perf, preds = models.evaluate(panel)
    return perf, preds, models.rf_importance(panel)


@st.cache_data
def run_sensitivity(panel):
    return sensitivity.analyse(panel)


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def figure(fig, caption, interpretation):
    st.pyplot(fig)
    st.caption(caption)
    st.markdown(f"**Interpretation.** {interpretation}")


panel, lines = load()
perf, preds, importance = run_models(panel)
page = st.sidebar.radio("Section", ["Overview", "Data and cleaning", "Exploratory analysis",
                                    "Statistical analysis", "Machine learning", "Sensitivity analysis", "AI assistant", "Conclusions"])
st.sidebar.markdown("---")
st.sidebar.caption("Data: USITC annual tariff data (HTS 0406) and FAOSTAT TCL, U.S. cheese, 2014-2024.")

# ---------------------------------------------------------------- Overview
if page == "Overview":
    st.title("U.S. Cheese Tariffs and Cheese Trade, 2014-2024")
    st.markdown("""
**Research question.** How do U.S. cheese imports and exports relate to the U.S. cheese tariff burden over 2014-2024?

**Data.**
- USITC annual tariff data: HTS lines under heading 0406 (cheese) for each year, 154 lines per year.
- FAOSTAT Trade: Crops and Livestock Products (TCL): U.S. import and export quantity and value for two cheese items,
  *Cheese from whole cow milk* and *Processed cheese*.

**Unit of analysis.** Item-year (2 items x 11 years = 22 rows).
""")
    n_changed, n_lines = eda.rate_changes(lines)
    c1, c2, c3 = st.columns(3)
    c1.metric("Cheese tariff lines per year", n_lines)
    c2.metric("Lines with a rate change, 2014-2024", n_changed)
    c3.metric("Item-year observations", len(panel))
    st.markdown("""
**Main point.** The general duty rates on cheese were the same in every year. The only tariff measure that varies over time
is the ad valorem equivalent (AVE) of the per-kg duties, which depends on import unit values. Results below should be read with this in mind.
""")
    st.subheader("AVE calculation")
    st.markdown("""
- Unit value (USD/kg) = import value (1000 USD) / import quantity (t)
- AVE of a per-kg duty = duty (USD/kg) / unit value (USD/kg)
- Ad valorem lines use their rate directly.
- Item-year rate = simple average of line AVEs.
""")
    spec = lines[lines.rtype == "specific"]
    c1, c2, c3 = st.columns(3)
    item = c1.selectbox("Item", ITEMS)
    sub = spec[spec["item"] == item]
    code = c2.selectbox("HTS line", sorted(sub.hts8.unique()), index=0)
    year = c3.selectbox("Year", sorted(lines.year.unique()), index=len(lines.year.unique()) - 1)
    row = sub[(sub.hts8 == code) & (sub.year == year)].iloc[0]
    pr = panel[(panel["item"] == item) & (panel.Year == year)].iloc[0]
    st.code(f"{row.brief_description[:90]}\n"
            f"duty                = ${row.spec:.3f}/kg\n"
            f"import value        = {pr.imp_val_k:,.0f} thousand USD\n"
            f"import quantity     = {pr.imp_qty_t:,.2f} t\n"
            f"unit value          = {pr.imp_val_k:,.0f} / {pr.imp_qty_t:,.2f} = ${pr.imp_uv:.3f}/kg\n"
            f"AVE                 = {row.spec:.3f} / {pr.imp_uv:.3f} = {row.ave * 100:.2f}%")

# ---------------------------------------------------------------- Data and cleaning
elif page == "Data and cleaning":
    st.title("Data and cleaning")
    st.subheader("Steps")
    st.markdown("""
1. Read the yearly USITC tariff database files (2014-2024) and keep HTS lines starting with 0406.
2. The 2020 file lists each line twice (mid-year effective dates, same rates); duplicates are dropped.
3. Parse the HTS general text rate into ad valorem, specific (USD/kg) or free. The text column is used because the numeric
   rate columns are truncated in older files (for example 8.5% shown as 8%).
4. Classify lines: over-quota (per-kg duty), quota-subject ad valorem (in-quota), non-quota ad valorem or free.
5. Map lines to FAOSTAT items: HTS 0406.30 is *Processed cheese*; all other 0406 lines are *Cheese from whole cow milk*.
6. Compute AVE for each line-year using the item's import unit value, then average by item and year.
7. Merge with FAOSTAT import and export quantity and value.
""")
    st.subheader("Tariff lines in 2024 by class")
    st.dataframe(eda.tariff_line_summary(lines, 2024))
    n_changed, n_lines = eda.rate_changes(lines)
    st.markdown(f"**Rate stability check.** {n_changed} of {n_lines} lines changed their general rate between 2014 and 2024.")
    st.subheader("Missing values")
    miss = eda.missing_summary(panel[[c for c in panel.columns if not c.endswith(("_l1", "_l2", "d_ave"))]])
    st.write("No missing values in the item-year panel." if miss.empty else miss)
    st.caption("Lagged variables and year-over-year changes are missing in the first years by construction.")
    st.subheader("FAOSTAT flagged values")
    st.dataframe(eda.data_quality_notes(panel))
    st.markdown("FAOSTAT flag X = value from an external organization, I = imputed by a receiving agency. "
                "These three whole-milk cheese import quantities are kept and noted, since dropping them would remove 3 of 11 years for that item.")
    st.subheader("Outlier flags")
    out = eda.outlier_flags(panel)
    st.dataframe(out)
    st.markdown("A value is flagged if it is outside 1.5 x IQR of the item's own series or has |z| > 2. All flags are in 2024. "
                "They are kept: 2024 is an official FAOSTAT value, and removing it would drop the last year of a short series.")

# ---------------------------------------------------------------- EDA
elif page == "Exploratory analysis":
    st.title("Exploratory analysis")
    st.subheader("Descriptive statistics by item")
    st.dataframe(eda.descriptive(panel))
    st.subheader("Group means by period")
    st.dataframe(eda.group_summary(panel))
    st.caption("Periods: 2014-2018 and 2019-2024.")

    nom = panel.groupby("item").nominal_adval_rate.first() * 100
    peak = panel.loc[panel.groupby("item").ave_overquota.idxmax()].set_index("item")
    low_uv = panel.loc[panel.groupby("item").imp_uv.idxmin()].set_index("item")
    figure(plots.fig_tariffs(panel),
           "Figure 1. Average ad valorem rate, over-quota AVE and import unit value by item, 2014-2024.",
           f"The average ad valorem rate is flat at {nom['Whole-milk cheese']:.1f}% (whole-milk) and {nom['Processed cheese']:.1f}% (processed). "
           f"The over-quota AVE moves, with its highest value in {int(peak.loc['Whole-milk cheese', 'Year'])} for whole-milk cheese "
           f"({peak.loc['Whole-milk cheese', 'ave_overquota'] * 100:.1f}%) and {int(peak.loc['Processed cheese', 'Year'])} for processed cheese "
           f"({peak.loc['Processed cheese', 'ave_overquota'] * 100:.1f}%). The lowest unit values fall in "
           f"{int(low_uv.loc['Whole-milk cheese', 'Year'])} and {int(low_uv.loc['Processed cheese', 'Year'])}, so the AVE moves with price, not with the legal duty.")

    imp_pk = panel.loc[panel.groupby("item").imp_qty_t.idxmax()].set_index("item")
    figure(plots.fig_trade(panel),
           "Figure 2. U.S. import and export quantity and value by item, 2014-2024.",
           f"Whole-milk cheese imports are highest in {int(imp_pk.loc['Whole-milk cheese', 'Year'])} "
           f"({imp_pk.loc['Whole-milk cheese', 'imp_qty_t']:,.0f} t) and processed cheese imports in {int(imp_pk.loc['Processed cheese', 'Year'])} "
           f"({imp_pk.loc['Processed cheese', 'imp_qty_t']:,.0f} t). Import value changes more smoothly than import quantity, "
           "and exports are larger than imports for both items and trend upward for whole-milk cheese.")

    m = stats_tests.mechanical_check(panel).set_index("item")
    figure(plots.fig_scatter(panel),
           "Figure 3. Top: over-quota AVE against import quantity. Bottom: AVE against import unit value with the identity AVE = duty / unit value (dashed).",
           f"Higher-AVE years are years of higher import quantity (log AVE vs log quantity correlation: "
           f"{m.loc['Whole-milk cheese', 'corr_logAVE_logImportQty']:.2f} whole-milk, {m.loc['Processed cheese', 'corr_logAVE_logImportQty']:.2f} processed). "
           "The bottom panels show why: AVE lies on the curve duty / unit value, and unit value is import value divided by import quantity, "
           "so quantity appears on both sides of the comparison.")

    hm = plots.heatmap_matrix(panel)
    figure(plots.fig_heatmap(panel),
           "Figure 4. Correlation matrix of AVE and trade variables after removing each item's mean.",
           f"AVE and import quantity are positively correlated ({hm.loc['AVE', 'log import qty']:.2f}) and AVE is almost perfectly negatively correlated with "
           f"log import unit value ({hm.loc['AVE', 'log import unit value']:.2f}). Lagged AVE is negatively correlated with import quantity "
           f"({hm.loc['AVE lag 1', 'log import qty']:.2f}). AVE has near-zero correlation with import value ({hm.loc['AVE', 'log import value']:.2f}).")

# ---------------------------------------------------------------- Statistics
elif page == "Statistical analysis":
    st.title("Statistical analysis")
    st.caption("n = 11 years per item. With samples this small, p-values are fragile and results are descriptive.")

    st.subheader("1. Correlation of AVE with trade variables")
    st.markdown(stats_tests.HYPOTHESES["correlation"])
    corr = stats_tests.correlation_table(panel)
    c1, c2 = st.columns(2)
    scope = c1.selectbox("Scope", corr.scope.unique(), index=2)
    lag = c2.selectbox("AVE lag (years)", [0, 1, 2], index=0)
    st.dataframe(corr[(corr.scope == scope) & (corr.lag == lag)].round(3).reset_index(drop=True))
    pq0 = corr[(corr.scope.str.startswith("Pooled")) & (corr.lag == 0) & (corr.outcome == "imp_qty_t")].iloc[0]
    pq1 = corr[(corr.scope.str.startswith("Pooled")) & (corr.lag == 1) & (corr.outcome == "imp_qty_t")].iloc[0]
    pe0 = corr[(corr.scope.str.startswith("Pooled")) & (corr.lag == 0) & (corr.outcome == "exp_qty_t")].iloc[0]
    st.markdown(f"**Interpretation.** Pooled, same-year AVE and import quantity: Pearson r = {pq0.pearson_r:.2f} (p {fmt_p(pq0.pearson_p)}), "
                f"Spearman rho = {pq0.spearman_rho:.2f} (p {fmt_p(pq0.spearman_p)}). H0 is rejected, but this correlation is built into the AVE formula "
                f"(see section 4). With AVE lagged one year the sign reverses: r = {pq1.pearson_r:.2f} (p {fmt_p(pq1.pearson_p)}), "
                f"which is what mean reversion in import quantity would produce. For exports, same-year r = {pe0.pearson_r:.2f} (p {fmt_p(pe0.pearson_p)}); "
                "H0 is not rejected, as expected since U.S. import duties do not apply to U.S. exports.")

    st.subheader("2. Before/after test around large AVE changes")
    st.markdown(stats_tests.HYPOTHESES["paired_t"] + "  \n" + stats_tests.HYPOTHESES["wilcoxon"])
    thr = st.slider("Minimum year-over-year AVE change (percentage points)", 1, 10, 3)
    ev = stats_tests.event_table(panel, thr / 100)
    if len(ev) >= 3:
        st.dataframe(ev.round(1))
        pt = stats_tests.paired_event_tests(ev)
        st.dataframe(pt.round(3))
        ri = pt[pt.variable == "imports"].iloc[0]
        up, dn = ev[ev.dAVE_pp > 0], ev[ev.dAVE_pp < 0]
        st.markdown(f"**Interpretation.** With {int(ri.n_events)} events, mean import change is {ri.mean_pct_change:.1f}%. "
                    f"Paired t-test: t = {ri.t_stat:.2f}, p {fmt_p(ri.t_p)}; Wilcoxon p {fmt_p(ri.wilcoxon_p)}. H0 is not rejected. "
                    f"The average is near zero because rises and falls cancel: imports changed by {up.imp_pct_change.mean():.0f}% on average when AVE rose "
                    f"and by {dn.imp_pct_change.mean():.0f}% when it fell. These changes follow unit-value swings, not changes in the legal duty.")
    else:
        st.warning("Fewer than 3 events at this threshold; lower the threshold.")

    st.subheader("3. Regression of import quantity on AVE")
    st.markdown(stats_tests.HYPOTHESES["ols"])
    ols = stats_tests.ols_models(panel)
    st.dataframe(ols.round(3))
    o0, o1 = ols.iloc[0], ols.iloc[1]
    st.markdown(f"**Interpretation.** Same-year AVE has coefficient {o0.coef:.2f} (p {fmt_p(o0.p_value)}) and one-year-lagged AVE has {o1.coef:.2f} "
                f"(p {fmt_p(o1.p_value)}) in log-import regressions with item effects. The sign depends on timing, so neither coefficient is a tariff effect. "
                "Both are association only.")

    st.subheader("4. Check on the AVE definition")
    mech = stats_tests.mechanical_check(panel)
    st.dataframe(mech.round(3))
    st.markdown("**Interpretation.** AVE is perfectly correlated with 1 / unit value (r = 1.00). Because unit value = import value / import quantity, "
                "a year with high import quantity and ordinary import value has a low unit value and therefore a high AVE. "
                "A positive AVE-quantity relationship can appear without any response to tariffs.")

# ---------------------------------------------------------------- ML
elif page == "Machine learning":
    st.title("Machine learning")
    st.markdown("""
**Target.** Log import quantity (predictions are converted back to tonnes).
**Baseline model.** Ridge regression (alpha chosen by leave-one-out cross-validation within the training years).
**Advanced model.** Random forest (300 trees, min. 2 samples per leaf).
**Features.** Set A: AVE_t, AVE_t-1, item. Set B: AVE_t-1, item (no same-year information).
**Validation.** Expanding window: train on years before t, test on year t, for t = 2019-2024 (12 test rows).
**Reference models.** Last year's imports; item mean over the training years.
""")
    st.dataframe(perf.round(3))
    best = perf.sort_values("MAE_t").iloc[0]
    base = perf[perf.model == "Item mean (training years)"].iloc[0]
    st.markdown(f"**Interpretation.** Pooled R-squared is high (up to {perf.R2_pooled.max():.2f}) because the two items differ in size by about 30x, "
                f"so the item indicator alone explains most variance. Within each item, R-squared is at most {max(perf.R2_whole_milk.max(), perf.R2_processed.max()):.2f}. "
                f"The lowest MAE is {best.MAE_t:,.0f} t ({best.model}, {best.features}), against {base.MAE_t:,.0f} t for the item-mean reference, "
                "a modest gain that is not supported by within-item R-squared. The random forest has a higher MAE than ridge and than the item-mean reference.")
    figure(plots.fig_ml(preds),
           "Figure 5. Held-out import quantity (2019-2024): actual values and predictions from ridge, random forest and the item mean.",
           "Models follow the direction of the 2020 drop but miss the 2024 increase and the 2022 level for processed cheese. "
           "With 4 to 9 training years per item, the models cannot learn a stable relationship.")
    st.subheader("Random forest feature importance (set A, full sample)")
    st.bar_chart(importance)
    st.caption("Figure 6. Random forest feature importance.")
    st.markdown(f"**Interpretation.** The item indicator carries {importance['is_proc'] * 100:.0f}% of importance; AVE_t and AVE_t-1 carry "
                f"{importance['ave'] * 100:.0f}% and {importance['ave_l1'] * 100:.0f}%. AVE adds little beyond item size.")

# ---------------------------------------------------------------- Sensitivity
elif page == "Sensitivity analysis":
    st.title("Sensitivity analysis: flagged FAOSTAT values")
    sens = run_sensitivity(panel)
    st.markdown("""
**Question.** Do the results depend on the three FAOSTAT import quantities that are not official values?

**Method.**
1. Identify import quantities with a FAOSTAT flag other than A (official).
2. Set those values to missing. The flagged quantity feeds the unit value and the AVE, so those are set to missing for the same item-years. Rows are blanked, not deleted, so lagged variables stay aligned.
3. Rerun the correlations, regressions, before/after test and models on both versions of the data.
4. Compare the results.
""")
    st.subheader("Flagged values")
    st.dataframe(sens["flagged"])
    st.subheader("Comparison")
    st.dataframe(sensitivity.display_table(sens["comparison"]), width="stretch")
    st.caption("Table: each statistic with the full data and with the flagged values removed. n is the number of observations used; for the before/after test it is the number of events; "
               "for the models it is the number of test rows scored in both versions.")
    st.markdown("**Interpretation.** " + sensitivity.interpretation(sens["comparison"]))
    st.subheader("Events after removing flagged values")
    st.dataframe(sens["Flagged values removed"]["events"].round(1))

# ---------------------------------------------------------------- AI assistant
elif page == "AI assistant":
    st.title("AI assistant")
    st.markdown("Questions go to an LLM through LangChain. The model receives a text summary of this project's results. "
                "Each interaction is saved to `docs/ai_interaction_log.csv`. After reading a response, record your evaluation and whether you accepted, "
                "modified or rejected it.")
    provider = st.sidebar.selectbox("LLM provider", list(llm.PROVIDERS))
    model_name = st.sidebar.text_input("Model name", llm.PROVIDERS[provider]["default_model"])
    key_in = st.sidebar.text_input("API key (optional if set as environment variable)", type="password")
    api_key = llm.get_key(provider, key_in)
    if not api_key:
        st.warning(f"No API key found. Set the {llm.PROVIDERS[provider]['env']} environment variable or enter a key in the sidebar.")

    results = {"performance": perf, "corr": stats_tests.correlation_table(panel),
               "paired": stats_tests.paired_event_tests(stats_tests.event_table(panel)), "ols": stats_tests.ols_models(panel)}
    context = llm.build_context(panel, results)
    with st.expander("Project summary sent to the model"):
        st.text(context)

    stage = st.selectbox("Stage", list(llm.PROMPT_TEMPLATES))
    question = st.text_area("Prompt", llm.PROMPT_TEMPLATES[stage], height=120)
    if st.button("Send", disabled=not (api_key and question.strip())):
        try:
            with st.spinner("Waiting for the model"):
                answer = llm.ask(llm.get_llm(provider, model_name, api_key), question, context)
            st.session_state["last_id"] = llm.log_interaction(stage, provider, model_name, question, answer)
            st.session_state["last_answer"] = answer
        except Exception as e:  # network, key or model-name errors
            st.error(f"Request failed: {e}")

    if "last_answer" in st.session_state:
        st.subheader("Response")
        st.markdown(st.session_state["last_answer"])
        st.subheader(f"Your evaluation (interaction {st.session_state['last_id']})")
        with st.form("evaluation"):
            ev_text = st.text_area("Evaluation: what is correct, what is wrong or unsupported by the data?")
            decision = st.radio("Decision", ["accepted", "modified", "rejected"], horizontal=True)
            just = st.text_area("Justification (what you did with the suggestion and why)")
            if st.form_submit_button("Save to log"):
                llm.update_decision(st.session_state["last_id"], ev_text, decision, just)
                st.success("Saved.")
    st.subheader("Interaction log")
    log = llm.read_log()
    st.dataframe(log)
    st.download_button("Download log (CSV)", log.to_csv(index=False), "ai_interaction_log.csv")

# ---------------------------------------------------------------- Conclusions
else:
    st.title("Conclusions")
    st.markdown("""
1. **Tariff rates were constant.** None of the 154 cheese tariff lines changed its general rate between 2014 and 2024.
2. **The varying tariff measure is price-driven.** AVE of per-kg duties = duty / unit value, so it moves when import unit values move.
3. **Imports.** Same-year AVE and import quantity are positively associated; lagged AVE and import quantity are negatively associated.
   The first is built into the AVE formula and the second is consistent with mean reversion. Neither identifies a tariff effect.
4. **Exports.** No relationship with U.S. AVE (not rejected at the 5% level), as expected for U.S. exports.
5. **Before/after test.** Not significant across 8 events; increases and decreases offset.
6. **Flagged FAOSTAT values.** Removing the three flagged whole-milk import quantities does not change the sign of any association or the size of the main coefficients (Sensitivity analysis page).
7. **Models.** Ridge has a modestly lower MAE than an item-mean reference on held-out years, with low within-item R-squared. The random forest has a higher MAE than both.

**Limitations.**
- 22 observations (2 items x 11 years); FAOSTAT import quantities for 2015, 2017 and 2018 (whole-milk) are flagged as external or imputed.
- HTS line to FAOSTAT item mapping is an assumption (0406.30 = processed cheese, other lines = whole-milk cheese).
- Additional duties outside HTS 0406 lines (for example Chapter 99 measures) and other countries' tariffs on U.S. cheese are not in the data.
- Results show association, not cause and effect.

**Possible extensions.** Add other countries' FAOSTAT cheese trade as a comparison group; add the two remaining FAOSTAT cheese items; add dated policy events.
""")
