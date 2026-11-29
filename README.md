# U.S. Cheese Tariffs and Cheese Trade, 2014-2024

CSC 405/605/705 individual project, Fall 2026.

## Objective
Study how the U.S. cheese tariff burden relates to U.S. cheese imports and exports, 2014-2024.
The nominal U.S. duty rates on cheese (HTS 0406) are constant over this period, so the tariff measure that varies
is the ad valorem equivalent (AVE) of per-kg duties, which depends on import unit values.

## Data sources
1. USITC annual tariff data (HTS): https://dataweb.usitc.gov/tariff/annual
2. FAOSTAT Trade: Crops and Livestock Products (TCL), cheese items: https://www.fao.org/faostat/en/#data/TCL

## Layout
```
data/raw/        FAOSTAT csv; HTS 0406 lines extracted from the yearly USITC files
data/processed/  tariff lines with AVE; item-year panel (output of src/data_prep.py)
src/             data_prep.py, extract_hts.py, eda.py, stats_tests.py, models.py, plots.py, sensitivity.py, llm.py, run_analysis.py
figures/         saved figures
report/          final report
docs/            AI interaction log (ai_interaction_log.md, ai_interaction_log.csv)
```

## Run
```
pip install -r requirements.txt
python src/data_prep.py
python src/run_analysis.py       # tables to data/processed/results/, figures to figures/
streamlit run src/app.py
python report/build_report.py    # regenerates report/final_report.pdf
```
The AI assistant page calls an LLM through LangChain (Google Gemini or OpenAI). Set `GOOGLE_API_KEY` or `OPENAI_API_KEY` as an environment variable,
or enter the key in the app sidebar. Keys are not committed. Interactions are logged to `docs/ai_interaction_log.csv`.

## AVE calculation
unit value (USD/kg) = import value (1000 USD) / import quantity (t)
AVE = specific duty (USD/kg) / unit value (USD/kg)
Ad valorem lines use the rate directly. Item-year rate is the simple average across lines.

## Assumptions
- HTS 0406.30 maps to FAOSTAT "Processed cheese"; all other 0406 lines map to "Cheese from whole cow milk".
- The HTS general text rate is used because the numeric columns are truncated in older files.
- Duplicate lines in the 2020 file (mid-year effective dates, same rates) are dropped.
