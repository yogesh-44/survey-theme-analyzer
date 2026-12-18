"""Survey Response Theme Analyzer — Streamlit Application (AI-37)."""

from __future__ import annotations

import html
import os
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

from src.data_utils import (
    DataValidationError,
    build_stratified_sample,
    collect_candidate_quotes,
    compute_group_satisfaction,
    compute_overall_metrics,
    compute_theme_by_group,
    compute_theme_summary,
    filter_responses,
    load_and_validate_csv,
    verify_assignment_completeness,
)
from src.groq_client import (
    DEFAULT_MODEL,
    SUPPORTED_MODELS,
    AIServiceError,
    assign_all_themes,
    create_groq_client,
    propose_themes,
    write_theme_report,
)
from src.pii import redact_series

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = APP_DIR / "data" / "survey_responses.csv"

st.set_page_config(
    page_title="Survey Response Theme Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400..700;1,9..40,400..700&family=JetBrains+Mono:wght@500;600&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
    :root {
        --font-display: 'Space Grotesk', sans-serif;
        --font-sans: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        --font-mono: 'JetBrains Mono', monospace;
        --brand-navy: #0F172A;
        --brand-blue: #2563EB;
        --brand-blue-dark: #1D4ED8;
        --brand-teal: #0D9488;
        --brand-indigo: #4F46E5;
        --surface: #FFFFFF;
        --border: #D1DCEB;
    }

    /* Hide Streamlit toolbar, Deploy button, and Sidebar cleanly */
    [data-testid="stHeader"] {
        background: transparent !important;
        height: 0 !important;
        min-height: 0 !important;
        overflow: hidden !important;
    }

    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stAppDeployButton"],
    .stAppDeployButton,
    #MainMenu,
    footer,
    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] {
        display: none !important;
    }

    /* Tinted multi-tone cool-blue & seafoam canvas */
    [data-testid="stAppViewContainer"],
    .stApp {
        background-color: #E5ECF6;
        background-image:
            radial-gradient(ellipse 62% 42% at 5% 0%, rgba(37, 99, 235, 0.16) 0%, transparent 65%),
            radial-gradient(ellipse 56% 40% at 95% 8%, rgba(13, 148, 136, 0.14) 0%, transparent 62%),
            linear-gradient(155deg, #E3EBF8 0%, #ECF1F9 52%, #E2F1EF 100%);
        background-attachment: fixed;
        color: #0F172A;
        font-family: var(--font-sans);
    }

    [data-testid="stMain"] {
        background: transparent !important;
    }

    /* Scoped typography — preserves Streamlit Material icons */
    .stApp p,
    .stApp li,
    .stApp label,
    .stApp input,
    .stApp textarea,
    .stApp button,
    [data-testid="stMarkdownContainer"],
    [data-testid="stCaptionContainer"] {
        font-family: var(--font-sans);
    }

    .stApp h1,
    .stApp h2,
    .stApp h3 {
        font-family: var(--font-display) !important;
        color: var(--brand-navy);
        letter-spacing: -0.02em;
    }

    .stApp h2,
    .stApp h3 {
        font-weight: 700 !important;
        font-size: 1.24rem !important;
        border-left: 4px solid var(--brand-blue);
        padding-left: 0.65rem;
        margin-top: 0.35rem !important;
    }

    .block-container {
        padding-top: 1.65rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Rich colored hero header card */
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #1E40AF 54%, #0F766E 100%);
        border-radius: 16px;
        padding: 1.55rem 1.9rem;
        margin-bottom: 1rem;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }

    .hero-title {
        font-family: var(--font-display);
        font-size: 2.05rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.025em;
        margin: 0 0 0.35rem 0;
        line-height: 1.18;
    }

    .hero-subtitle {
        font-family: var(--font-sans);
        font-size: 0.97rem;
        color: #DBEAFE;
        margin: 0 0 1rem 0;
        line-height: 1.45;
    }

    .hero-steps {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }

    .hero-step {
        font-family: var(--font-mono);
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.12);
        color: #E0F2FE;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }

    .hero-step-active {
        background: #FFFFFF;
        color: #1E3A8A;
        border-color: #FFFFFF;
    }

    /* Colored-accent KPI cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid var(--border);
        border-top: 4px solid var(--brand-blue);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
    }

    [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(2) div[data-testid="stMetric"] {
        border-top-color: var(--brand-teal);
    }

    [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(3) div[data-testid="stMetric"] {
        border-top-color: var(--brand-indigo);
    }

    [data-testid="stHorizontalBlock"] > [data-testid="column"]:nth-child(4) div[data-testid="stMetric"] {
        border-top-color: #EA580C;
    }

    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        font-size: 0.83rem;
        color: #475569;
    }

    div[data-testid="stMetricValue"] {
        font-family: var(--font-mono) !important;
        font-variant-numeric: tabular-nums;
        font-weight: 600;
        color: #0F172A;
    }

    /* Voice-of-respondent highlight cards */
    .quote-card {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    .quote-praise {
        border-left: 4px solid #0D9488;
        background: linear-gradient(90deg, #F0FDFA 0%, #FFFFFF 28%);
    }

    .quote-issue {
        border-left: 4px solid #EA580C;
        background: linear-gradient(90deg, #FFF7ED 0%, #FFFFFF 28%);
    }

    .quote-meta {
        font-family: var(--font-mono);
        font-size: 0.74rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
        color: #334155;
    }

    .quote-text {
        font-family: var(--font-sans);
        font-size: 0.91rem;
        color: #0F172A;
        line-height: 1.45;
        margin: 0;
    }

    /* Surfaces & bordered SaaS cards */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--surface);
        border: 1px solid var(--border) !important;
        border-radius: 14px !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.045);
    }

    [data-testid="stExpander"] {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--surface);
        border: 1.5px dashed #60A5FA;
        border-radius: 12px;
    }

    .config-badge {
        display: inline-block;
        font-family: var(--font-mono);
        font-size: 0.74rem;
        font-weight: 600;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        margin-right: 0.4rem;
        margin-bottom: 0.35rem;
        background: #EFF6FF;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
    }

    .config-badge-warn {
        background: #FFFBEB;
        color: #92400E;
        border-color: #FDE68A;
    }

    .config-badge-ok {
        background: #ECFDF5;
        color: #065F46;
        border-color: #A7F3D0;
    }

    .site-footer {
        margin-top: 2.5rem;
        padding: 1rem 0.5rem 0.25rem 0.5rem;
        border-top: 1px solid var(--border);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
        font-size: 0.82rem;
        color: #475569;
    }

    /* Vibrant professional buttons */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        border: 1px solid #1D4ED8;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 9px;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }

    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.06);
    }

    .stButton > button[kind="secondary"],
    .stDownloadButton > button {
        background-color: var(--surface);
        border: 1px solid #CBD5E1;
        color: #1E293B;
        font-weight: 600;
        border-radius: 9px;
    }

    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button:hover {
        background-color: #EFF6FF;
        border-color: #93C5FD;
        color: #1D4ED8;
    }

    /* Colored segmented tabs */
    [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background-color: #D8E2F0;
        padding: 0.32rem;
        border-radius: 11px;
    }

    [data-baseweb="tab"] {
        border-radius: 8px;
        font-family: var(--font-display);
        font-weight: 600;
        font-size: 0.89rem;
        color: #334155;
        padding: 0.45rem 0.95rem;
    }

    [aria-selected="true"][data-baseweb="tab"] {
        background-color: var(--surface);
        color: var(--brand-blue-dark);
        box-shadow: 0 2px 5px rgba(15, 23, 42, 0.08);
    }

    hr {
        border-color: var(--border);
        margin: 1.4rem 0;
    }
</style>
"""


def style_plotly_chart(fig, height: int, *, showlegend: bool = False, extra_margin: dict | None = None) -> None:
    """Apply cohesive executive typography and clean white-card styling to Plotly figures."""
    margin = dict(t=46, b=20, l=12, r=12)
    if extra_margin:
        margin.update(extra_margin)
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="DM Sans, sans-serif", color="#0F172A", size=12.5),
        title_font=dict(family="Space Grotesk, sans-serif", color="#0F172A", size=16),
        showlegend=showlegend,
        height=height,
        margin=margin,
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1")


def resolve_groq_api_key() -> tuple[str, str]:
    """Read GROQ_API_KEY from st.secrets first, then .env / environment variables."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip(), "st.secrets"
    except Exception:
        pass

    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key and env_key != "your_groq_api_key_here":
        return env_key, ".env / environment"

    return "", "not configured"


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    defaults = {
        "raw_df": None,
        "dataset_label": None,
        "redaction_count": 0,
        "proposed_themes": [],
        "approved_themes": [],
        "tagged_df": None,
        "theme_report_md": "",
        "audit_sample_ids": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state["raw_df"] is None and SAMPLE_CSV_PATH.exists():
        try:
            sample_df = load_and_validate_csv(SAMPLE_CSV_PATH)
            prepare_dataset(sample_df, "data/survey_responses.csv")
        except DataValidationError:
            pass


def reset_analysis_outputs() -> None:
    """Clear downstream AI outputs whenever a new dataset is loaded."""
    st.session_state["proposed_themes"] = []
    st.session_state["approved_themes"] = []
    st.session_state["tagged_df"] = None
    st.session_state["theme_report_md"] = ""
    st.session_state["audit_sample_ids"] = []


def prepare_dataset(df: pd.DataFrame, label: str) -> None:
    """Attach PII-redacted text column and store validated DataFrame in session state."""
    redacted_answers, hit_count = redact_series(df["answer"].tolist())
    prepared = df.copy()
    prepared["redacted_answer"] = redacted_answers
    st.session_state["raw_df"] = prepared
    st.session_state["dataset_label"] = label
    st.session_state["redaction_count"] = hit_count
    reset_analysis_outputs()


def render_configuration_bar() -> tuple[str, str, int, int]:
    """Render compact inline settings panel; return (api_key, model, sample_size, batch_size)."""
    configured_key, key_source = resolve_groq_api_key()
    env_model = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip()
    default_idx = SUPPORTED_MODELS.index(env_model) if env_model in SUPPORTED_MODELS else 0

    with st.expander("Settings", expanded=False):
        c1, c2, c3, c4 = st.columns([1.5, 1.3, 1.1, 1.1])
        with c1:
            if configured_key:
                st.success(f"GROQ_API_KEY loaded from `{key_source}`.")
                api_key = configured_key
            else:
                api_key = st.text_input(
                    "Groq API Key",
                    type="password",
                    placeholder="gsk_...",
                    help="Used in memory for this session only.",
                ).strip()
        with c2:
            model = st.selectbox("Groq Model", options=list(SUPPORTED_MODELS), index=default_idx)
        with c3:
            sample_size = st.slider(
                "Proposal Sample Size",
                min_value=20,
                max_value=50,
                value=36,
                step=4,
            )
        with c4:
            batch_size = st.slider(
                "Batch Coding Size",
                min_value=10,
                max_value=30,
                value=20,
                step=5,
            )

    return api_key, model, sample_size, batch_size


def render_header() -> None:
    """Render clean colored hero header with live pipeline step indicator."""
    has_data = st.session_state["raw_df"] is not None
    has_tagged = st.session_state["tagged_df"] is not None
    step1_cls = "hero-step hero-step-active" if has_data else "hero-step"
    step2_cls = "hero-step hero-step-active" if st.session_state["proposed_themes"] else "hero-step"
    step3_cls = "hero-step hero-step-active" if has_tagged else "hero-step"

    st.markdown(
        f'<div class="hero-banner">'
        f'<h1 class="hero-title">Survey Response Theme Analyzer</h1>'
        f'<p class="hero-subtitle">'
        f"Explore respondent sentiment, discover qualitative themes with AI, and generate an executive quote report."
        f"</p>"
        f'<div class="hero-steps">'
        f'<span class="{step1_cls}">01 · Data &amp; Sentiment Overview</span>'
        f'<span class="{step2_cls}">02 · AI Theme Discovery</span>'
        f'<span class="{step3_cls}">03 · Analytics &amp; Report</span>'
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


_STOPWORDS = frozenset(
    {
        "about", "after", "again", "all", "also", "always", "and", "another", "any", "are",
        "around", "because", "been", "before", "being", "between", "both", "but", "can",
        "could", "during", "each", "even", "every", "for", "from", "get", "getting", "good",
        "great", "had", "has", "have", "having", "help", "here", "how", "into", "its", "just",
        "like", "make", "makes", "many", "more", "most", "much", "need", "needs", "not", "now",
        "often", "only", "other", "our", "out", "over", "really", "should", "some", "sometimes",
        "still", "such", "than", "that", "the", "their", "them", "then", "there", "these",
        "they", "this", "those", "through", "time", "too", "very", "want", "was", "way",
        "well", "were", "what", "when", "whenever", "where", "which", "while", "who", "will",
        "with", "would", "your",
    }
)


def compute_sentiment_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Positive / Neutral / Critical percentages per respondent group."""
    tagged = df.assign(
        sentiment_tier=pd.cut(
            df["satisfaction"],
            bins=[0.0, 2.5, 3.5, 5.5],
            labels=["Critical (1–2★)", "Neutral (3★)", "Positive (4–5★)"],
        )
    )
    counts = (
        tagged.groupby(["respondent_group", "sentiment_tier"], observed=False)
        .size()
        .reset_index(name="count")
    )
    totals = counts.groupby("respondent_group")["count"].transform("sum")
    counts["share_pct"] = ((counts["count"] / totals.replace(0, 1)) * 100).round(1)
    return counts


def compute_top_keywords(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Extract top recurring meaningful topic words across open-ended responses."""
    counter: Counter[str] = Counter()
    for text in df["answer"].astype(str):
        tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
        unique_tokens = {tok for tok in tokens if tok not in _STOPWORDS}
        counter.update(unique_tokens)
    rows = [{"topic": word.title(), "mentions": count} for word, count in counter.most_common(top_n)]
    return pd.DataFrame(rows)


def render_quote_highlights(df: pd.DataFrame) -> None:
    """Render top positive and critical respondent quote cards directly from the dataset."""
    informative = df[df["answer"].str.len() >= 30]
    source = informative if not informative.empty else df

    praise_rows = source[source["satisfaction"] >= 4].sort_values(
        by=["satisfaction", "response_id"], ascending=[False, True]
    ).head(2)
    issue_rows = source[source["satisfaction"] <= 2].sort_values(
        by=["satisfaction", "response_id"], ascending=[True, True]
    ).head(2)

    cards: list[str] = []
    for _, row in praise_rows.iterrows():
        cards.append(
            f'<div class="quote-card quote-praise">'
            f'<div class="quote-meta">HIGHLIGHT · {html.escape(str(row["respondent_group"]))} · '
            f'Score {row["satisfaction"]}/5 ({html.escape(str(row["response_id"]))})</div>'
            f'<p class="quote-text">“{html.escape(str(row["answer"]))}”</p>'
            f"</div>"
        )
    for _, row in issue_rows.iterrows():
        cards.append(
            f'<div class="quote-card quote-issue">'
            f'<div class="quote-meta">PAIN POINT · {html.escape(str(row["respondent_group"]))} · '
            f'Score {row["satisfaction"]}/5 ({html.escape(str(row["response_id"]))})</div>'
            f'<p class="quote-text">“{html.escape(str(row["answer"]))}”</p>'
            f"</div>"
        )
    if cards:
        st.markdown("".join(cards), unsafe_allow_html=True)
    else:
        st.info("No matching quotes found for this filter.")


def render_schema_and_methodology(df: pd.DataFrame) -> None:
    """Render dataset profile, CSV schema guide, sample download, and AI methodology."""
    left_card, right_card = st.columns(2)
    with left_card:
        with st.container(border=True):
            st.markdown("**Dataset Health & Required CSV Schema**")
            avg_words = round(float(df["answer"].str.split().str.len().mean()), 1) if len(df) else 0.0
            st.markdown(
                f"- **Active Dataset**: `{st.session_state['dataset_label']}`\n"
                f"- **Validated Rows**: `{len(df)}` (unique IDs, valid 1–5 scores)\n"
                f"- **Avg Answer Length**: `{avg_words}` words per response\n"
                f"- **Required Columns**: `response_id`, `respondent_group`, `question`, `answer`, `satisfaction`"
            )
            if SAMPLE_CSV_PATH.exists():
                st.download_button(
                    label="Download Sample CSV Template",
                    data=SAMPLE_CSV_PATH.read_bytes(),
                    file_name="survey_responses_sample.csv",
                    mime="text/csv",
                )

    with right_card:
        with st.container(border=True):
            st.markdown("**3-Stage AI & Privacy Architecture**")
            st.markdown(
                "1. **Automated PII Redaction**: Emails, phone numbers, URLs, and ID numbers are masked locally before any AI request.\n"
                "2. **Stratified Theme Discovery**: Sends only a balanced sample (`question` + redacted `answer`) to propose 5–8 themes for human review.\n"
                "3. **100% Deterministic Analytics**: Every response is mapped to one approved theme or `'Other'`; all counts, averages, and shares are computed strictly with `pandas`."
            )


def render_upload_and_overview() -> None:
    """Section 1: CSV upload, schema validation, and multi-tab pandas diagnostics."""
    st.subheader("1. Survey Dataset & Sentiment Diagnostics")

    with st.container(border=True):
        col_upload, col_sample = st.columns([3, 1.3], vertical_alignment="bottom")
        with col_upload:
            uploaded_file = st.file_uploader(
                "Upload CSV (response_id, respondent_group, question, answer, satisfaction)",
                type=["csv"],
            )
        with col_sample:
            use_sample = st.button(
                "Reset to Sample Dataset",
                use_container_width=True,
                disabled=not SAMPLE_CSV_PATH.exists(),
                help="Load data/survey_responses.csv (165 synthetic responses)",
            )

    if uploaded_file is not None:
        file_signature = f"upload:{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state["dataset_label"] != file_signature:
            try:
                df = load_and_validate_csv(uploaded_file)
                prepare_dataset(df, file_signature)
            except DataValidationError as exc:
                st.error(f"Invalid CSV file: {exc}")
                return
    elif use_sample:
        try:
            df = load_and_validate_csv(SAMPLE_CSV_PATH)
            prepare_dataset(df, "data/survey_responses.csv")
        except DataValidationError as exc:
            st.error(f"Sample CSV validation failed: {exc}")
            return

    df = st.session_state["raw_df"]
    if df is None:
        return

    redactions = st.session_state["redaction_count"]
    if redactions > 0:
        st.warning(f"PII scrubber masked {redactions} identifying item(s) before AI processing.")

    metrics = compute_overall_metrics(df)
    low_score_pct = round(float((df["satisfaction"] <= 2).mean() * 100), 1) if len(df) else 0.0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Responses", f"{metrics['total_responses']}", f"{metrics['group_count']} groups")
    k2.metric("Avg Satisfaction", f"{metrics['avg_satisfaction']} / 5.0", f"Median {metrics['median_satisfaction']}")
    k3.metric("Positive Share (4–5★)", f"{metrics['positive_pct']}%")
    k4.metric("Low-Score Share (1–2★)", f"{low_score_pct}%")

    group_df = compute_group_satisfaction(df)
    rating_dist = (
        df.assign(score=df["satisfaction"].round().astype(int))
        .groupby("score", as_index=False)
        .agg(response_count=("response_id", "count"))
        .sort_values("score")
    )
    rating_dist["score_label"] = rating_dist["score"].astype(str) + "★"
    score_colors = {"1★": "#EF4444", "2★": "#F97316", "3★": "#F59E0B", "4★": "#0D9488", "5★": "#2563EB"}

    tab_overview, tab_signals, tab_explorer, tab_schema = st.tabs(
        [
            "📊 Sentiment Overview",
            "💬 Topic Signals & Quotes",
            "🔎 Response Explorer",
            "📘 Schema & Methodology",
        ]
    )

    with tab_overview:
        chart_left, chart_right = st.columns(2)
        with chart_left:
            with st.container(border=True):
                fig_sat = px.bar(
                    group_df,
                    x="respondent_group",
                    y="avg_satisfaction",
                    text="avg_satisfaction",
                    color="respondent_group",
                    color_discrete_sequence=["#2563EB", "#0D9488", "#6366F1", "#F59E0B"],
                    labels={"respondent_group": "Group", "avg_satisfaction": "Avg Score (1–5)"},
                    title="Average Satisfaction by Group",
                )
                style_plotly_chart(fig_sat, height=290, showlegend=False, extra_margin=dict(t=46, b=12))
                fig_sat.update_layout(yaxis_range=[0, 5.4])
                fig_sat.update_traces(textposition="outside", textfont_color="#0F172A")
                st.plotly_chart(fig_sat, use_container_width=True)

        with chart_right:
            with st.container(border=True):
                fig_dist = px.bar(
                    rating_dist,
                    x="score_label",
                    y="response_count",
                    text="response_count",
                    color="score_label",
                    color_discrete_map=score_colors,
                    labels={"score_label": "Rating", "response_count": "Responses"},
                    title="Satisfaction Rating Distribution (1★–5★)",
                )
                style_plotly_chart(fig_dist, height=290, showlegend=False, extra_margin=dict(t=46, b=12))
                fig_dist.update_traces(textposition="outside", textfont_color="#0F172A")
                st.plotly_chart(fig_dist, use_container_width=True)

        sentiment_df = compute_sentiment_breakdown(df)
        question_df = (
            df.groupby("question", dropna=False)
            .agg(
                responses=("response_id", "count"),
                avg_satisfaction=("satisfaction", "mean"),
                positive_pct=("satisfaction", lambda s: (s >= 4).mean() * 100),
            )
            .reset_index()
            .sort_values("responses", ascending=False)
        )
        question_df["avg_satisfaction"] = question_df["avg_satisfaction"].round(2)
        question_df["positive_pct"] = question_df["positive_pct"].round(1)

        row2_left, row2_right = st.columns([1.05, 1.15])
        with row2_left:
            with st.container(border=True):
                fig_mix = px.bar(
                    sentiment_df,
                    x="share_pct",
                    y="respondent_group",
                    color="sentiment_tier",
                    orientation="h",
                    barmode="stack",
                    text="share_pct",
                    color_discrete_map={
                        "Positive (4–5★)": "#0D9488",
                        "Neutral (3★)": "#F59E0B",
                        "Critical (1–2★)": "#EF4444",
                    },
                    labels={"share_pct": "Share (%)", "respondent_group": "Group", "sentiment_tier": "Sentiment"},
                    title="Sentiment Composition by Group",
                )
                style_plotly_chart(fig_mix, height=280, showlegend=True, extra_margin=dict(t=46, b=15))
                fig_mix.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.32, x=0))
                fig_mix.update_traces(texttemplate="%{text:.0f}%", textposition="inside")
                st.plotly_chart(fig_mix, use_container_width=True)

        with row2_right:
            with st.container(border=True):
                sub_grp, sub_q = st.tabs(["Breakdown by Group", "Breakdown by Question"])
                with sub_grp:
                    st.dataframe(
                        group_df.rename(
                            columns={
                                "respondent_group": "Group",
                                "response_count": "Responses",
                                "avg_satisfaction": "Avg Score",
                                "min_satisfaction": "Min",
                                "max_satisfaction": "Max",
                                "positive_share_pct": "Positive (%)",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
                with sub_q:
                    st.dataframe(
                        question_df.rename(
                            columns={
                                "question": "Survey Question",
                                "responses": "Responses",
                                "avg_satisfaction": "Avg Score",
                                "positive_pct": "Positive (%)",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

    with tab_signals:
        sig_left, sig_right = st.columns([1, 1.15])
        with sig_left:
            with st.container(border=True):
                kw_df = compute_top_keywords(df, top_n=10)
                if not kw_df.empty:
                    fig_kw = px.bar(
                        kw_df.sort_values("mentions", ascending=True),
                        x="mentions",
                        y="topic",
                        orientation="h",
                        text="mentions",
                        color="mentions",
                        color_continuous_scale=["#93C5FD", "#2563EB", "#1E3A8A"],
                        labels={"mentions": "Response Mentions", "topic": "Topic Keyword"},
                        title="Top Recurring Feedback Topics",
                    )
                    style_plotly_chart(fig_kw, height=380, showlegend=False, extra_margin=dict(t=46, b=12))
                    fig_kw.update_layout(coloraxis_showscale=False)
                    fig_kw.update_traces(textposition="outside", textfont_color="#0F172A")
                    st.plotly_chart(fig_kw, use_container_width=True)
                else:
                    st.info("Not enough text to extract recurring keywords.")

        with sig_right:
            with st.container(border=True):
                st.markdown("**Voice of the Respondent — Highlights**")
                group_options = ["All Groups"] + sorted(df["respondent_group"].unique().tolist())
                chosen_group = st.selectbox("Filter Quotes by Group", options=group_options, key="quote_group_filter")
                quote_df = df if chosen_group == "All Groups" else df[df["respondent_group"] == chosen_group]
                render_quote_highlights(quote_df)

    with tab_explorer:
        with st.container(border=True):
            exp_c1, exp_c2, exp_c3 = st.columns([1.2, 1.1, 1.5])
            with exp_c1:
                preview_groups = st.multiselect(
                    "Filter Group",
                    options=sorted(df["respondent_group"].unique().tolist()),
                    default=sorted(df["respondent_group"].unique().tolist()),
                    key="raw_preview_groups",
                )
            with exp_c2:
                preview_sat = st.slider(
                    "Satisfaction Range",
                    1.0,
                    5.0,
                    (1.0, 5.0),
                    step=1.0,
                    key="raw_preview_sat",
                )
            with exp_c3:
                preview_search = st.text_input(
                    "Search Answers",
                    placeholder="e.g. wifi, bus, lab, teachers",
                    key="raw_preview_search",
                )
            preview_df = filter_responses(
                df,
                groups=preview_groups,
                satisfaction_range=preview_sat,
                search_query=preview_search,
            )
            st.caption(f"Showing **{len(preview_df)}** of **{len(df)}** responses")
            display_cols = ["response_id", "respondent_group", "question", "answer", "satisfaction"]
            st.dataframe(preview_df[display_cols], use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Filtered Responses (.csv)",
                data=preview_df[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="filtered_survey_responses.csv",
                mime="text/csv",
            )

    with tab_schema:
        render_schema_and_methodology(df)


def render_theme_discovery_and_assignment(
    api_key: str,
    model: str,
    sample_size: int,
    batch_size: int,
) -> None:
    """Section 2: Propose 5-8 themes from sample, approve list, and batch-assign every row."""
    df = st.session_state["raw_df"]
    if df is None:
        return

    st.subheader("2. AI Theme Discovery & Batch Coding (Groq API)")

    key_badge_cls = "config-badge config-badge-ok" if api_key else "config-badge config-badge-warn"
    key_badge_txt = "Groq Key: Ready" if api_key else "Groq Key: Set in Settings above"
    with st.container(border=True):
        st.markdown(
            f'<span class="{key_badge_cls}">{key_badge_txt}</span>'
            f'<span class="config-badge">Model: {html.escape(model)}</span>'
            f'<span class="config-badge">Sample: {min(sample_size, len(df))} rows</span>'
            f'<span class="config-badge">Batch: {batch_size} rows</span>',
            unsafe_allow_html=True,
        )
        col_btn, col_note = st.columns([1.5, 2.5], vertical_alignment="center")
        with col_btn:
            propose_clicked = st.button(
                "Propose 5–8 Themes from Sample",
                type="primary",
                use_container_width=True,
            )
        with col_note:
            st.caption(
                f"Sends a stratified sample of {min(sample_size, len(df))} redacted rows "
                "(only `question` and `answer`) to Groq to propose distinct qualitative themes."
            )

    if propose_clicked:
        try:
            client = create_groq_client(api_key)
            sampled_df = build_stratified_sample(df, sample_size=sample_size)
            sample_records = sampled_df.to_dict(orient="records")
            with st.spinner("Analyzing sample responses with Groq..."):
                proposed = propose_themes(client=client, model=model, sample_records=sample_records)
            st.session_state["proposed_themes"] = proposed
            st.session_state["tagged_df"] = None
            st.session_state["theme_report_md"] = ""
            st.success(f"Proposed {len(proposed)} themes. Review or edit them below before coding.")
        except AIServiceError as exc:
            st.error(str(exc))

    proposed = st.session_state["proposed_themes"]
    if not proposed:
        return

    st.markdown("**Review & Edit Approved Themes** (`Other` is reserved automatically as fallback)")
    editable_df = pd.DataFrame(proposed)
    edited_df = st.data_editor(
        editable_df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "name": st.column_config.TextColumn("Theme Name", required=True, max_chars=60),
            "description": st.column_config.TextColumn("Scope Description", max_chars=200),
        },
        key="theme_editor",
    )

    candidate_themes = [
        str(name).strip()
        for name in edited_df["name"].tolist()
        if str(name).strip() and str(name).strip().lower() != "other"
    ]
    # Deduplicate preserving order
    approved_themes = list(dict.fromkeys(candidate_themes))

    assign_clicked = st.button(
        f"Approve {len(approved_themes)} Themes & Assign All {len(df)} Responses",
        type="primary",
        disabled=len(approved_themes) < 1,
    )

    if assign_clicked:
        if len(approved_themes) < 5 or len(approved_themes) > 8:
            st.warning(
                f"Note: Best practice specifies 5–8 themes (currently {len(approved_themes)}). "
                "Proceeding with your approved list."
            )
        try:
            client = create_groq_client(api_key)
            batch_records = (
                df[["response_id", "question", "redacted_answer"]]
                .rename(columns={"redacted_answer": "answer"})
                .to_dict(orient="records")
            )
            progress_bar = st.progress(0, text="Coding responses in batches...")

            def update_progress(done_batches: int, total_batches: int) -> None:
                pct = int((done_batches / total_batches) * 100)
                progress_bar.progress(
                    pct,
                    text=f"Processed batch {done_batches} of {total_batches}...",
                )

            assignments = assign_all_themes(
                client=client,
                model=model,
                records=batch_records,
                approved_themes=approved_themes,
                batch_size=batch_size,
                on_batch_progress=update_progress,
            )
            progress_bar.empty()

            tagged = df.copy()
            tagged["assigned_theme"] = tagged["response_id"].map(assignments).fillna("Other")
            st.session_state["approved_themes"] = approved_themes
            st.session_state["tagged_df"] = tagged
            st.session_state["theme_report_md"] = ""
            st.session_state["audit_sample_ids"] = []
            st.rerun()
        except AIServiceError as exc:
            st.error(str(exc))


def render_results_and_report(api_key: str, model: str) -> None:
    """Section 3: Completeness verification, charts, report generation, table explorer, and audit."""
    tagged_df = st.session_state["tagged_df"]
    approved_themes = st.session_state["approved_themes"]
    if tagged_df is None or not approved_themes:
        return

    st.divider()
    st.subheader("3. Theme Analytics, Frequency Chart & Executive Report")

    verification = verify_assignment_completeness(tagged_df, approved_themes)
    if not verification["is_valid"]:
        st.error(
            f"Assignment verification failed: {verification['assigned_rows']} / {verification['total_rows']} "
            f"valid assignments. Invalid labels: {verification['invalid_themes']}"
        )
        return

    coverage_pct = round(
        (verification["assigned_rows"] / verification["total_rows"]) * 100, 1
    ) if verification["total_rows"] else 0.0
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Assigned Rows", f"{verification['assigned_rows']} / {verification['total_rows']}")
    v2.metric("Assignment Coverage", f"{coverage_pct}%")
    v3.metric("Approved Themes", f"{len(approved_themes)}")
    v4.metric("Mapped to 'Other'", f"{verification['other_count']}")

    theme_summary = compute_theme_summary(tagged_df)
    by_group = compute_theme_by_group(tagged_df)

    tab_analytics, tab_report, tab_table, tab_audit = st.tabs(
        [
            "📈 Theme Charts & Summary",
            "📝 Executive Theme Report",
            "🔎 Theme-Tagged Table & Export",
            "✅ 20-Row QA Audit",
        ]
    )

    with tab_analytics:
        fig_freq = px.bar(
            by_group,
            x="theme",
            y="response_count",
            color="respondent_group",
            barmode="group",
            text="response_count",
            color_discrete_sequence=["#2563EB", "#0D9488", "#6366F1", "#F59E0B"],
            labels={
                "theme": "Assigned Theme",
                "response_count": "Response Count",
                "respondent_group": "Respondent Group",
            },
            title="Theme Frequency by Respondent Group",
        )
        style_plotly_chart(fig_freq, height=420, showlegend=True, extra_margin=dict(t=50, b=40))
        fig_freq.update_layout(
            xaxis_tickangle=-20,
            legend_title_text="Respondent Group",
        )
        fig_freq.update_traces(textposition="outside", textfont_color="#0F172A")
        st.plotly_chart(fig_freq, use_container_width=True)

        st.markdown("**Theme Summary Table (Computed with pandas)**")
        st.dataframe(
            theme_summary.rename(
                columns={
                    "theme": "Theme",
                    "response_count": "Count",
                    "share_pct": "Share (%)",
                    "avg_satisfaction": "Avg Satisfaction",
                    "positive_share_pct": "Positive (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_report:
        st.caption(
            "Generates an executive report strictly from pandas-computed counts/averages "
            "and selects one verbatim quote per theme from the dataset."
        )
        if st.button("Generate Theme Report with Quotes", type="primary"):
            try:
                client = create_groq_client(api_key)
                overall = compute_overall_metrics(tagged_df)
                stats_payload = {
                    "overall": overall,
                    "group_satisfaction": compute_group_satisfaction(tagged_df).to_dict(orient="records"),
                    "themes": theme_summary.to_dict(orient="records"),
                }
                quotes_payload = collect_candidate_quotes(tagged_df, max_per_theme=5)
                with st.spinner("Writing executive theme report with Groq..."):
                    report_md = write_theme_report(
                        client=client,
                        model=model,
                        stats_payload=stats_payload,
                        quotes_payload=quotes_payload,
                    )
                st.session_state["theme_report_md"] = report_md
            except AIServiceError as exc:
                st.error(str(exc))

        if st.session_state["theme_report_md"]:
            st.markdown(st.session_state["theme_report_md"])
            st.download_button(
                label="Download Theme Report (.md)",
                data=st.session_state["theme_report_md"].encode("utf-8"),
                file_name="survey_theme_report.md",
                mime="text/markdown",
            )

    with tab_table:
        f1, f2, f3, f4 = st.columns([1.2, 1.4, 1.2, 1.4])
        with f1:
            selected_groups = st.multiselect(
                "Respondent Group",
                options=sorted(tagged_df["respondent_group"].unique().tolist()),
                default=sorted(tagged_df["respondent_group"].unique().tolist()),
            )
        with f2:
            selected_themes = st.multiselect(
                "Assigned Theme",
                options=theme_summary["theme"].tolist(),
                default=theme_summary["theme"].tolist(),
            )
        with f3:
            sat_range = st.slider("Satisfaction Range", 1.0, 5.0, (1.0, 5.0), step=1.0)
        with f4:
            keyword = st.text_input("Search Keyword", placeholder="e.g. wifi, bus, lab")

        filtered_df = filter_responses(
            tagged_df,
            groups=selected_groups,
            themes=selected_themes,
            satisfaction_range=sat_range,
            search_query=keyword,
        )
        st.caption(f"Showing **{len(filtered_df)}** of **{len(tagged_df)}** responses (filtered via pandas).")

        export_cols = [
            "response_id",
            "respondent_group",
            "question",
            "answer",
            "satisfaction",
            "assigned_theme",
        ]
        st.dataframe(filtered_df[export_cols], use_container_width=True, hide_index=True)

        csv_bytes = tagged_df[export_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Theme-Tagged CSV",
            data=csv_bytes,
            file_name="survey_responses_tagged.csv",
            mime="text/csv",
        )

    with tab_audit:
        st.markdown(
            "Manually spot-check **20 sampled assignments** to measure human-AI agreement rate "
            "(Responsible AI & Evaluation check)."
        )
        sample_count = min(20, len(tagged_df))
        if not st.session_state["audit_sample_ids"] or st.button("Resample 20 Rows"):
            sampled_ids = (
                tagged_df.sample(n=sample_count, random_state=42)["response_id"].tolist()
            )
            st.session_state["audit_sample_ids"] = sampled_ids

        audit_df = tagged_df[tagged_df["response_id"].isin(st.session_state["audit_sample_ids"])][
            ["response_id", "respondent_group", "answer", "assigned_theme"]
        ].copy()
        audit_df["agree"] = True

        edited_audit = st.data_editor(
            audit_df,
            use_container_width=True,
            hide_index=True,
            disabled=["response_id", "respondent_group", "answer", "assigned_theme"],
            column_config={
                "agree": st.column_config.CheckboxColumn("Human Agrees?", default=True),
            },
            key="qa_audit_editor",
        )
        agreed = int(edited_audit["agree"].sum())
        total_audit = len(edited_audit)
        agreement_rate = round((agreed / total_audit) * 100, 1) if total_audit else 0.0
        st.metric("Measured Agreement Rate (Spot Check)", f"{agreement_rate}% ({agreed}/{total_audit})")
        audit_summary = (
            f"QA Audit Summary — Sampled: {total_audit} rows | "
            f"Agreed: {agreed} | Agreement Rate: {agreement_rate}%"
        )
        st.code(audit_summary, language="text")
        st.download_button(
            label="Download 20-Row QA Audit (.csv)",
            data=edited_audit.to_csv(index=False).encode("utf-8"),
            file_name="qa_audit_20_rows.csv",
            mime="text/csv",
        )


def render_footer() -> None:
    """Render clean website footer."""
    st.markdown(
        '<div class="site-footer">'
        "<span><strong>Survey Response Theme Analyzer</strong> · Qualitative &amp; Quantitative Survey Intelligence</span>"
        "<span>Deterministic pandas analytics · Automated PII scrubbing · Groq JSON coding</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Application entrypoint."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    render_header()
    api_key, model, sample_size, batch_size = render_configuration_bar()
    render_upload_and_overview()
    render_theme_discovery_and_assignment(api_key, model, sample_size, batch_size)
    render_results_and_report(api_key, model)
    render_footer()


if __name__ == "__main__":
    main()
