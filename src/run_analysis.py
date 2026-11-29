"""Run EDA, statistical tests and models. Writes tables to data/processed/results/ and figures to figures/.
Usage: python src/run_analysis.py   (run src/data_prep.py first)"""
import os
import pandas as pd

import eda, models, plots, sensitivity, stats_tests

HERE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(HERE, "..", "data", "processed")
RES = os.path.join(PROC, "results")
FIG = os.path.join(HERE, "..", "figures")


def load():
    panel = pd.read_csv(os.path.join(PROC, "panel_item_year.csv"))
    lines = pd.read_csv(os.path.join(PROC, "tariff_lines_with_ave.csv"), dtype={"hts8": str})
    return panel, lines


def main():
    os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    panel, lines = load()
    n_changed, n_lines = eda.rate_changes(lines)
    print(f"tariff lines with a rate change 2014-2024: {n_changed} of {n_lines}")
    eda.descriptive(panel).to_csv(os.path.join(RES, "descriptive.csv"))
    eda.group_summary(panel).to_csv(os.path.join(RES, "group_summary.csv"))
    eda.outlier_flags(panel).to_csv(os.path.join(RES, "outlier_flags.csv"), index=False)
    eda.data_quality_notes(panel).to_csv(os.path.join(RES, "fao_flagged_values.csv"), index=False)
    eda.tariff_line_summary(lines).to_csv(os.path.join(RES, "tariff_line_summary_2024.csv"))

    corr = stats_tests.correlation_table(panel); corr.to_csv(os.path.join(RES, "correlations.csv"), index=False)
    mech = stats_tests.mechanical_check(panel); mech.to_csv(os.path.join(RES, "mechanical_check.csv"), index=False)
    ev = stats_tests.event_table(panel); ev.to_csv(os.path.join(RES, "events.csv"), index=False)
    pt = stats_tests.paired_event_tests(ev); pt.to_csv(os.path.join(RES, "paired_tests.csv"), index=False)
    ols = stats_tests.ols_models(panel); ols.to_csv(os.path.join(RES, "ols.csv"), index=False)
    perf, preds = models.evaluate(panel)
    perf.to_csv(os.path.join(RES, "model_performance.csv"), index=False)
    preds.to_csv(os.path.join(RES, "model_predictions.csv"), index=False)
    models.rf_importance(panel).to_csv(os.path.join(RES, "rf_importance.csv"))

    sens = sensitivity.analyse(panel)
    sens["comparison"].to_csv(os.path.join(RES, "sensitivity_comparison.csv"), index=False)
    sensitivity.display_table(sens["comparison"]).to_csv(os.path.join(RES, "sensitivity_table.csv"), index=False)
    sens["Flagged values removed"]["events"].to_csv(os.path.join(RES, "sensitivity_events.csv"), index=False)
    sens["Flagged values removed"]["perf"].to_csv(os.path.join(RES, "sensitivity_model_performance.csv"), index=False)
    print(sensitivity.display_table(sens["comparison"]).to_string(index=False))

    for name, f in [("fig1_tariffs", plots.fig_tariffs(panel)), ("fig2_trade", plots.fig_trade(panel)),
                    ("fig3_scatter", plots.fig_scatter(panel)), ("fig4_heatmap", plots.fig_heatmap(panel)),
                    ("fig5_model_predictions", plots.fig_ml(preds))]:
        f.savefig(os.path.join(FIG, name + ".png"), dpi=160)
    print(pt.round(3).to_string(index=False)); print(ols.round(3).to_string(index=False))
    print(perf.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
