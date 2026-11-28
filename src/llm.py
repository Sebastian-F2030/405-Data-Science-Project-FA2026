"""LLM helpers: LangChain chain for project questions, and a CSV log of AI interactions.

Providers: Google Gemini (langchain-google-genai) or OpenAI (langchain-openai).
API keys come from the GOOGLE_API_KEY / OPENAI_API_KEY environment variable or are passed in by the app.
Never commit keys."""
import os
from datetime import datetime

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(HERE, "..", "docs", "ai_interaction_log.csv")
LOG_COLS = ["id", "timestamp", "stage", "provider", "model", "prompt", "response",
            "evaluation", "decision", "justification"]
PROVIDERS = {
    "Google Gemini": {"env": "GOOGLE_API_KEY", "default_model": "gemini-2.5-flash"},
    "OpenAI": {"env": "OPENAI_API_KEY", "default_model": "gpt-4o-mini"},
}
SYSTEM_PROMPT = (
    "You are assisting with a university data science project on U.S. cheese tariffs and cheese trade (2014-2024). "
    "Use only the project summary below for numbers; if something is not in the summary, say it is not available. "
    "Be concise and technical. State limitations. Do not make causal claims that the data cannot support.\n\n"
    "PROJECT SUMMARY\n{context}"
)
PROMPT_TEMPLATES = {
    "Cleaning decision": "The FAOSTAT import quantities for whole-milk cheese in 2015, 2017 and 2018 are flagged as external or imputed. "
                         "Should they be kept, dropped or replaced? Give a recommendation with reasons.",
    "Choice of tariff measure": "The nominal cheese duty rates did not change in 2014-2024, so the AVE of per-kg duties is used as the tariff measure. "
                                "Assess this choice and name the main risks.",
    "Interpret a test": "Explain what the paired before/after test and the regression results mean, and what they do not show.",
    "Model assessment": "Assess the ridge and random forest results. What would you change given the sample size?",
    "Free question": "",
}


def get_key(provider, override=None):
    return override or os.environ.get(PROVIDERS[provider]["env"], "")


def get_llm(provider, model, api_key):
    """Return a LangChain chat model. Imports are inside the function so the app runs without the provider packages."""
    if provider == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0.2)
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=model, api_key=api_key, temperature=0.2)


def build_context(panel, results):
    """Plain-text summary of the project and its results, passed to the model."""
    perf = results["performance"]
    pt = results["paired"]
    ols = results["ols"]
    corr = results["corr"]
    pooled = corr[corr.scope.str.startswith("Pooled")]
    lines = [
        "Data: USITC HTS 0406 tariff lines (154 per year) and FAOSTAT U.S. cheese trade, items: whole-milk cheese, processed cheese; 2014-2024; 22 item-year rows.",
        "Tariff: general duty rates unchanged for all 154 lines. AVE of per-kg duty = duty / import unit value (import value / import quantity). Item rate = simple average of line AVEs.",
        f"Over-quota AVE range: whole-milk {panel[panel['item'] == 'Whole-milk cheese'].ave.min() * 100:.1f}%-{panel[panel['item'] == 'Whole-milk cheese'].ave.max() * 100:.1f}%, "
        f"processed {panel[panel['item'] == 'Processed cheese'].ave.min() * 100:.1f}%-{panel[panel['item'] == 'Processed cheese'].ave.max() * 100:.1f}%.",
        "FAOSTAT flags: whole-milk import quantity 2015 = external value (X), 2017 and 2018 = imputed (I).",
        "Pooled correlations (item means removed, logs): "
        + "; ".join(f"AVE lag {r.lag} vs {r.outcome}: r={r.pearson_r:.2f}, p={r.pearson_p:.3f}" for r in pooled.itertuples()
                    if r.outcome in ("imp_qty_t", "exp_qty_t") and r.lag in (0, 1)),
        "Paired before/after tests (events with |change in AVE| >= 3 pp): "
        + "; ".join(f"{r.variable}: n={r.n_events}, mean change={r.mean_pct_change:.1f}%, t p={r.t_p:.3f}, Wilcoxon p={r.wilcoxon_p:.3f}" for r in pt.itertuples()),
        "OLS log imports on AVE with item effects: "
        + "; ".join(f"{r.model}: coef={r.coef:.2f}, p={r.p_value:.3f}" for r in ols.head(3).itertuples()),
        "Models (expanding window, test 2019-2024): "
        + "; ".join(f"{r.model} [{r.features}]: MAE={r.MAE_t:,.0f} t, R2 pooled={r.R2_pooled:.2f}, R2 whole-milk={r.R2_whole_milk:.2f}, R2 processed={r.R2_processed:.2f}" for r in perf.itertuples()),
        "Known issue: AVE = duty / (import value / import quantity), so AVE is mechanically linked to import quantity.",
    ]
    return "\n".join(lines)


def ask(llm, question, context):
    """Run the prompt through the model with a LangChain chain (prompt | model | parser)."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, "question": question})


# ---------------------------------------------------------------- interaction log
def read_log():
    if os.path.exists(LOG_PATH):
        return pd.read_csv(LOG_PATH, dtype=str).fillna("")
    return pd.DataFrame(columns=LOG_COLS)


def log_interaction(stage, provider, model, prompt, response):
    """Append a new interaction (evaluation and decision are filled in later by the user). Returns its id."""
    log = read_log()
    new_id = str(len(log) + 1)
    row = dict(id=new_id, timestamp=datetime.now().isoformat(timespec="seconds"), stage=stage, provider=provider,
               model=model, prompt=prompt, response=response, evaluation="", decision="", justification="")
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    pd.concat([log, pd.DataFrame([row])], ignore_index=True)[LOG_COLS].to_csv(LOG_PATH, index=False)
    return new_id


def update_decision(log_id, evaluation, decision, justification):
    log = read_log()
    m = log.id == str(log_id)
    log.loc[m, ["evaluation", "decision", "justification"]] = [evaluation, decision, justification]
    log.to_csv(LOG_PATH, index=False)
