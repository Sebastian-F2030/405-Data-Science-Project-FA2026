# U.S. Cheese Tariffs and Cheese Trade, 2014-2024

CSC 405/605/705 individual project, Fall 2026.

## Objective
Study how the U.S. cheese tariff burden relates to U.S. cheese imports and exports, 2014-2024.
The nominal U.S. duty rates on cheese (HTS 0406) are constant over this period, so the tariff measure that varies
is the ad valorem equivalent (AVE) of per-kg duties, which depends on import unit values.

## Data sources
1. USITC annual tariff data (HTS): https://dataweb.usitc.gov/tariff/annual
2. FAOSTAT Trade: Crops and Livestock Products (TCL), cheese items: https://www.fao.org/faostat/en/#data/TCL

Data covers two FAOSTAT cheese items (cheese from whole cow milk, processed cheese) for the United States, 2014-2024 (22 item-year rows),
and the 154 HTS 0406 tariff lines in each year's USITC file.

## Layout
```
data/raw/        FAOSTAT csv; HTS 0406 lines extracted from the yearly USITC files
data/processed/  tariff lines with AVE; item-year panel (output of src/data_prep.py)
data/processed/results/   result tables from src/run_analysis.py (tests, models, sensitivity analysis)
src/             app.py (Streamlit report), data_prep.py, extract_hts.py, eda.py, stats_tests.py, models.py,
                 sensitivity.py, plots.py, llm.py, run_analysis.py
figures/         saved figures
docs/            ai_interaction_log.csv (AI assistant interactions, with evaluation and decision)
```

## Run
Requires Python 3.11 or newer.
```
pip install -r requirements.txt
python src/data_prep.py          # rebuilds data/processed/ from data/raw/ (optional, outputs are included)
python src/run_analysis.py       # tables to data/processed/results/, figures to figures/ (optional)
python -m streamlit run src/app.py
```

## Streamlit app
Sections: Overview (with an AVE calculator), Data and cleaning, Exploratory analysis, Statistical analysis,
Machine learning, Sensitivity analysis, AI assistant, Conclusions.

The AI assistant page calls an LLM through LangChain (Google Gemini or OpenAI). Set `GOOGLE_API_KEY` or `OPENAI_API_KEY`
as an environment variable, or enter the key in the app sidebar. Keys are not committed.
Each interaction is saved to `docs/ai_interaction_log.csv`; the evaluation and decision are entered in the app.

## Methods
- Cleaning: HTS 0406 lines extracted for 2014-2024, duplicates removed, rates parsed, lines mapped to FAOSTAT items, merged with trade data.
  Outliers and FAOSTAT-flagged values are flagged and kept.
- Statistics: Pearson and Spearman correlations (lags 0-2), paired t-test and Wilcoxon test around large AVE changes, OLS with item effects.
- Models: ridge regression (baseline) and random forest (advanced), expanding-window validation for 2019-2024.
- Sensitivity analysis: the main results rerun with the flagged FAOSTAT import quantities (2015, 2017, 2018) removed.

## AVE calculation
unit value (USD/kg) = import value (1000 USD) / import quantity (t)
AVE = specific duty (USD/kg) / unit value (USD/kg)
Ad valorem lines use the rate directly. Item-year rate is the simple average across lines.

## Assumptions
- HTS 0406.30 maps to FAOSTAT "Processed cheese"; all other 0406 lines map to "Cheese from whole cow milk".
- The HTS general text rate is used because the numeric columns are truncated in older files.
- Duplicate lines in the 2020 file (mid-year effective dates, same rates) are dropped.
