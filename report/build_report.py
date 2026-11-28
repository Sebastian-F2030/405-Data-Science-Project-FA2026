"""Build report/final_report.pdf from the saved results and figures.
Usage: python report/build_report.py   (run src/data_prep.py and src/run_analysis.py first)"""
import os
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "data", "processed", "results")
FIG = os.path.join(HERE, "..", "figures")
PROC = os.path.join(HERE, "..", "data", "processed")
OUT = os.path.join(HERE, "final_report.pdf")

REPO_URL = "[GitHub repository URL]"
AUTHOR = "Sebastian Foreman"
STUDENT_ID = "881721086"

panel = pd.read_csv(os.path.join(PROC, "panel_item_year.csv"))
lines = pd.read_csv(os.path.join(PROC, "tariff_lines_with_ave.csv"), dtype={"hts8": str})
rd = lambda f: pd.read_csv(os.path.join(RES, f))
corr, ols, paired, ev = rd("correlations.csv"), rd("ols.csv"), rd("paired_tests.csv"), rd("events.csv")
perf, mech, flags, outl, imp = rd("model_performance.csv"), rd("mechanical_check.csv"), rd("fao_flagged_values.csv"), rd("outlier_flags.csv"), rd("rf_importance.csv")
lsum = rd("tariff_line_summary_2024.csv")

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceBefore=12, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, keepWithNext=1)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=13.5, alignment=TA_LEFT, spaceAfter=6)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.5, leading=11, textColor=colors.HexColor("#444444"))
SM = ParagraphStyle("SM", parent=B, fontSize=8.5, leading=11)
TODO = ParagraphStyle("TODO", parent=B, backColor=colors.HexColor("#fff3cd"), borderPadding=4)
S = []


def p(t, st=B): S.append(Paragraph(t, st))
def todo(t): S.append(Paragraph("[TO COMPLETE] " + t, TODO))


def table(df, widths=None, caption=None):
    data = [list(df.columns)] + df.astype(str).values.tolist()
    data = [[Paragraph(str(c), SM) for c in r] for r in data]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")), ("GRID", (0, 0), (-1, -1), .4, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    S.append(t)
    if caption: p(caption, CAP)
    else: S.append(Spacer(1, 6))


def fig(name, caption, w=6.5):
    from PIL import Image as PI
    path = os.path.join(FIG, name)
    iw, ih = PI.open(path).size
    S.append(Image(path, width=w * inch, height=w * inch * ih / iw))
    p(caption, CAP)


def pv(x): return "<0.001" if x < 0.001 else f"{x:.3f}"


wm, pr = panel[panel["item"] == "Whole-milk cheese"], panel[panel["item"] == "Processed cheese"]
n_lines = lines[lines.year == 2024].shape[0]

# ------------------------------------------------------------------ title
S.append(Paragraph("U.S. Cheese Tariffs and Cheese Trade, 2014-2024", ParagraphStyle("T", parent=ss["Title"], fontSize=19)))
p(f"{AUTHOR} (ID {STUDENT_ID})<br/>CSC 405/605/705, Fall 2026, Individual Project<br/>Repository: {REPO_URL}")
todo("Replace the repository URL above (set REPO_URL in report/build_report.py) and confirm the course section.")

# ------------------------------------------------------------------ 1
p("1. Introduction", H1)
p("Tariffs are a trade policy tool that affects producers, importers and policymakers. This project asks how U.S. cheese imports and exports "
  "relate to the U.S. cheese tariff burden over 2014-2024. The analysis uses U.S. tariff schedule data and FAOSTAT trade data for two cheese items: "
  "cheese from whole cow milk and processed cheese.")
p("A first check of the tariff data changed the framing of the question. None of the 154 cheese tariff lines changed its general duty rate between 2014 and 2024. "
  "The only tariff measure that varies over time is the ad valorem equivalent (AVE) of per-kg duties, which depends on import unit values. "
  "The report therefore examines how the AVE relates to trade, and whether that relationship can be read as a tariff effect.")

# ------------------------------------------------------------------ 2
p("2. Data", H1)
p("<b>USITC annual tariff data</b> (https://dataweb.usitc.gov/tariff/annual): yearly Harmonized Tariff Schedule files for 2014-2024. "
  f"Lines under HTS heading 0406 (cheese) were extracted: 154 lines per year, 1,694 line-years in total ({n_lines} in 2024).")
p("<b>FAOSTAT Trade: Crops and Livestock Products</b> (https://www.fao.org/faostat/en/#data/TCL): U.S. import and export quantity (tonnes) and value "
  "(1000 USD) for <i>Cheese from whole cow milk</i> and <i>Processed cheese</i>, 2014-2024.")
p("The unit of analysis is the item-year (2 items x 11 years = 22 observations). The FAOSTAT extract does not include the other two FAOSTAT cheese items "
  "(skimmed cow milk cheese and cheese from the milk of other animals), so the analysis covers two items.")

# ------------------------------------------------------------------ 3
p("3. Data cleaning and preprocessing", H1)
for t in [
    "Extract HTS lines starting with 0406 from each yearly file. The 2014-2016 files are pipe-delimited and later files comma-delimited.",
    "The 2020 file lists each line twice because of mid-year effective dates. The two rows have identical rates, so duplicates were dropped (306 rows to 154).",
    "Parse the general text rate (for example '10%', '$1.227/kg', 'Free'). The text column is used because the numeric rate columns are truncated in older files "
    "(8.5% appears as 8% in 2016-2020). Using the text rate, no line changes its rate in any year.",
    "Classify lines as over-quota (per-kg duty), quota-subject ad valorem (in-quota), or non-quota ad valorem or free.",
    "Map lines to FAOSTAT items. HTS 0406.30 is mapped to processed cheese; all other 0406 lines are mapped to cheese from whole cow milk. This mapping is an assumption.",
    "Compute AVE for each line-year and average by item and year (simple average).",
    "Merge with FAOSTAT quantity and value. The FAOSTAT table has no missing values or duplicates.",
]:
    p("&bull; " + t)
p("<b>AVE calculation.</b> Unit value (USD/kg) = import value (1000 USD) / import quantity (t). For a per-kg duty, AVE = duty (USD/kg) / unit value (USD/kg). "
  "Ad valorem lines use the rate directly. Example, line 0406.90.12 (cheddar, $1.227/kg), whole-milk cheese, 2024: "
  "unit value = 1,939,766 / 205,142.8 = $9.456/kg; AVE = 1.227 / 9.456 = 12.98%.")
t24 = lsum.copy()
t24.columns = ["Item", "Class", "Lines", "Mean ad valorem", "Mean duty (USD/kg)"]
table(t24, [1.2 * inch, 2.4 * inch, .6 * inch, 1.1 * inch, 1.3 * inch], "Table 1. Tariff lines in 2024 by item and class.")
p("<b>Data quality.</b> FAOSTAT flags three whole-milk cheese import quantities as non-official: 2015 (external organization) and 2017 and 2018 (imputed). "
  "They were kept, since removing them would drop 3 of 11 years for that item, and they are noted where relevant. "
  "Outlier screening (1.5 x IQR rule and |z| > 2) flagged only 2024 values: whole-milk cheese imports, import value and exports, and processed cheese imports. "
  "These are official FAOSTAT values and were kept.")

# ------------------------------------------------------------------ 4
p("4. Exploratory analysis", H1)
nom = panel.groupby("item").nominal_adval_rate.first() * 100
pk = panel.loc[panel.groupby("item").ave_overquota.idxmax()].set_index("item")
fig("fig1_tariffs.png", "Figure 1. Average ad valorem rate, over-quota AVE and import unit value by item, 2014-2024.")
p(f"The average ad valorem rate is constant at {nom['Whole-milk cheese']:.1f}% (whole-milk) and {nom['Processed cheese']:.1f}% (processed). "
  f"The over-quota AVE ranges from {wm.ave.min() * 100:.1f}% to {wm.ave.max() * 100:.1f}% for whole-milk cheese and from {pr.ave.min() * 100:.1f}% to {pr.ave.max() * 100:.1f}% for processed cheese. "
  f"It peaks in {int(pk.loc['Whole-milk cheese', 'Year'])} and {int(pk.loc['Processed cheese', 'Year'])} (whole-milk and processed), the years with the lowest import unit values. "
  "The AVE changes with price, not with the legal duty.")
fig("fig2_trade.png", "Figure 2. U.S. import and export quantity and value by item, 2014-2024.")
p(f"Mean imports are {wm.imp_qty_t.mean():,.0f} t (whole-milk) and {pr.imp_qty_t.mean():,.0f} t (processed); mean exports are {wm.exp_qty_t.mean():,.0f} t and {pr.exp_qty_t.mean():,.0f} t. "
  "Exports exceed imports for both items. Import quantity is more volatile than import value, with the largest values in 2024 for both items.")
fig("fig3_scatter.png", "Figure 3. Top: over-quota AVE against import quantity. Bottom: AVE against import unit value, with the identity AVE = duty / unit value (dashed).", 5.6)
m = mech.set_index("item")
p(f"AVE and import quantity move together (correlation of logs: {m.loc['Whole-milk cheese', 'corr_logAVE_logImportQty']:.2f} whole-milk, {m.loc['Processed cheese', 'corr_logAVE_logImportQty']:.2f} processed). "
  "The bottom panels show that all points lie on the curve duty / unit value. Since unit value is import value divided by import quantity, quantity enters both sides of the comparison.")
fig("fig4_heatmap.png", "Figure 4. Correlation matrix of AVE and trade variables after removing each item's mean.", 4.6)
import sys
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import plots
hm = plots.heatmap_matrix(panel)
p(f"AVE has a correlation of {hm.loc['AVE', 'log import qty']:.2f} with log import quantity, {hm.loc['AVE', 'log import unit value']:.2f} with log import unit value, "
  f"{hm.loc['AVE', 'log import value']:.2f} with log import value, and {hm.loc['AVE', 'log export qty']:.2f} with log export quantity. "
  f"Lagged AVE has a correlation of {hm.loc['AVE lag 1', 'log import qty']:.2f} with log import quantity.")

# ------------------------------------------------------------------ 5
p("5. Statistical analysis", H1)
p("With 11 observations per item, p-values are fragile and results are best read as descriptive.")
p("5.1 Correlation", H2)
p("H0: the correlation between the over-quota AVE (lagged k years) and the trade variable is 0. H1: it is not 0. Pearson correlation tests a linear relationship; "
  "Spearman correlation is a rank-based check. Pooled results use logs with item means removed.")
c = corr[corr.scope.str.startswith("Pooled") & corr.lag.isin([0, 1]) & corr.outcome.isin(["imp_qty_t", "exp_qty_t"])].copy()
c = pd.DataFrame({"Lag": c.lag, "Outcome": c.outcome.map({"imp_qty_t": "Import quantity", "exp_qty_t": "Export quantity"}),
                  "Pearson r": c.pearson_r.round(3), "p": c.pearson_p.map(pv), "Spearman rho": c.spearman_rho.round(3), "p (S)": c.spearman_p.map(pv), "n": c.n.astype(int)})
table(c, None, "Table 2. Pooled correlations between AVE and trade quantity.")
r0 = corr[corr.scope.str.startswith("Pooled") & (corr.lag == 0) & (corr.outcome == "imp_qty_t")].iloc[0]
r1 = corr[corr.scope.str.startswith("Pooled") & (corr.lag == 1) & (corr.outcome == "imp_qty_t")].iloc[0]
p(f"Same-year AVE and import quantity: r = {r0.pearson_r:.2f} (p {pv(r0.pearson_p)}), so H0 is rejected. This correlation follows from the AVE formula (Section 4). "
  f"With AVE lagged one year, r = {r1.pearson_r:.2f} (p {pv(r1.pearson_p)}). The sign reverses, consistent with mean reversion in import quantity. "
  "For exports, H0 is not rejected at lag 0.")
p("5.2 Before/after comparison", H2)
p("Events are item-years where the over-quota AVE changed by at least 3 percentage points from the prior year (8 events). H0: mean log import quantity is the same in the year before and the year of the change. "
  "Tests: paired t-test and Wilcoxon signed-rank test.")
e = ev[["item", "year", "dAVE_pp", "imp_pct_change", "unit_value_before", "unit_value_after"]].round(1)
e.columns = ["Item", "Year", "AVE change (pp)", "Import change (%)", "Unit value before", "Unit value after"]
table(e, None, "Table 3. Events, with the change in import quantity and unit value.")
pi_ = paired[paired.variable == "imports"].iloc[0]
up, dn = ev[ev.dAVE_pp > 0], ev[ev.dAVE_pp < 0]
p(f"Mean import change across events is {pi_.mean_pct_change:.1f}% (paired t = {pi_.t_stat:.2f}, p = {pv(pi_.t_p)}; Wilcoxon p = {pv(pi_.wilcoxon_p)}). H0 is not rejected. "
  f"Imports rose by {up.imp_pct_change.mean():.0f}% on average when AVE rose and fell by {abs(dn.imp_pct_change.mean()):.0f}% when it fell, so the average is near zero. "
  "In every event the AVE change comes with an opposite change in unit value.")
p("5.3 Regression", H2)
p("log(import quantity) = a + b x AVE + item effect, with HC3 robust standard errors. H0: b = 0.")
o = ols.head(3)[["model", "coef", "std_err", "p_value", "r_squared", "n"]].copy()
o["p_value"] = o.p_value.map(pv); o = o.round(3); o.columns = ["Model", "Coefficient", "Std. error", "p", "R-squared", "n"]
table(o, None, "Table 4. Regressions with item effects.")
p(f"The same-year coefficient is {ols.iloc[0].coef:.2f} (p {pv(ols.iloc[0].p_value)}) and the one-year-lagged coefficient is {ols.iloc[1].coef:.2f} (p {pv(ols.iloc[1].p_value)}). "
  "The sign changes with timing, and neither coefficient identifies a tariff effect. The export regression has p = "
  f"{pv(ols.iloc[2].p_value)}; H0 is not rejected.")

# ------------------------------------------------------------------ 6
p("6. Machine learning", H1)
p("Target: log import quantity (predictions converted to tonnes). Baseline: ridge regression (alpha by cross-validation on the training years). "
  "Advanced model: random forest (300 trees, minimum 2 samples per leaf). Features: set A is AVE_t, AVE_t-1 and an item indicator; set B is AVE_t-1 and the item indicator. "
  "Validation: expanding window, trained on years before t and tested on year t for t = 2019-2024 (12 test rows). Reference models: last year's imports and the item mean over the training years.")
pf = perf.copy()
pf = pf[["features", "model", "MAE_t", "RMSE_t", "R2_pooled", "R2_whole_milk", "R2_processed"]].round(2)
pf["MAE_t"] = pf.MAE_t.map(lambda x: f"{x:,.0f}"); pf["RMSE_t"] = pf.RMSE_t.map(lambda x: f"{x:,.0f}")
pf.columns = ["Features", "Model", "MAE (t)", "RMSE (t)", "R2 pooled", "R2 whole-milk", "R2 processed"]
table(pf, [1.3*inch, 1.1*inch, .7*inch, .75*inch, .7*inch, .8*inch, .8*inch], "Table 5. Held-out performance, test years 2019-2024.")
fig("fig5_model_predictions.png", "Figure 5. Held-out import quantity: actual values and predictions.", 6.2)
best = perf.sort_values("MAE_t").iloc[0]; base = perf[perf.model == "Item mean (training years)"].iloc[0]
imp = imp.set_index(imp.columns[0]).iloc[:, 0]
p(f"The lowest MAE is {best.MAE_t:,.0f} t ({best.model}, {best.features}), against {base.MAE_t:,.0f} t for the item-mean reference. "
  f"Pooled R-squared is high ({perf.R2_pooled.max():.2f} at most) because the two items differ in size by about 30 times; within each item R-squared is at most "
  f"{max(perf.R2_whole_milk.max(), perf.R2_processed.max()):.2f}. The random forest has a higher MAE than ridge and than the item-mean reference. "
  f"In the random forest, the item indicator carries {imp['is_proc'] * 100:.0f}% of feature importance and AVE_t and AVE_t-1 carry {imp['ave'] * 100:.0f}% and {imp['ave_l1'] * 100:.0f}%. "
  "With 4 to 9 training years per item, the models cannot learn a stable relationship.")

# ------------------------------------------------------------------ 7
p("7. AI-assisted analysis", H1)
todo("This section must describe the real use of AI in the project and must be written by the author. Include the LLM integration in the Streamlit app "
     "(LangChain, provider and model used) and a set of representative interactions from docs/ai_interaction_log.csv. For each: the prompt, the response, "
     "an evaluation of it, and whether it was accepted, modified or rejected, with the reason. Add any other AI use (for example for code or writing).")
table(pd.DataFrame([["", "", "", "", ""]], columns=["Stage", "Prompt", "Response (summary)", "Evaluation", "Decision and reason"]),
      [.9 * inch, 1.6 * inch, 1.6 * inch, 1.5 * inch, 1.4 * inch], "Table 6. Representative AI interactions (to be completed).")

# ------------------------------------------------------------------ 8
p("8. Conclusions and limitations", H1)
for t in [
    "General duty rates on cheese did not change between 2014 and 2024 (0 of 154 lines).",
    "The AVE of per-kg duties varies because it equals duty divided by unit value. Its relationship with import quantity is built into the formula, so the same-year association does not identify a tariff effect.",
    "Lagged AVE is negatively associated with imports, which is consistent with mean reversion in import quantity.",
    "No relationship was found between AVE and exports, as expected for U.S. exports.",
    "The before/after test across 8 events was not significant. Ridge regression had a modestly lower MAE than the item-mean reference; the random forest did not.",
]:
    p("&bull; " + t)
p("<b>Limitations.</b> 22 observations; three imputed or external FAOSTAT values; the HTS-to-FAOSTAT mapping is an assumption; FAOSTAT items cover only two cheese categories; "
  "additional duties outside HTS 0406 lines and other countries' tariffs on U.S. cheese are not in the data; results show association, not cause and effect.")
p("<b>Extensions.</b> Add other countries' FAOSTAT cheese trade as a comparison group, add the remaining FAOSTAT cheese items, and add dated policy events.")

p("References", H1)
p("USITC. Harmonized Tariff Schedule annual tariff data. https://dataweb.usitc.gov/tariff/annual<br/>"
  "FAO. FAOSTAT, Trade: Crops and Livestock Products. https://www.fao.org/faostat/en/#data/TCL")

doc = SimpleDocTemplate(OUT, pagesize=letter, leftMargin=.9 * inch, rightMargin=.9 * inch, topMargin=.8 * inch, bottomMargin=.8 * inch,
                        title="U.S. Cheese Tariffs and Cheese Trade, 2014-2024", author=AUTHOR)
doc.build(S)
print("wrote", OUT)
