"""Survey Response Theme Analyzer — Streamlit Application (AI-37)."""

from __future__ import annotations

import os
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
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.75rem;
        padding-bottom: 2.5rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .status-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .pill-ok {
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #BBF7D0;
    }
    .pill-warn {
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .pill-info {
        background-color: #DBEAFE;
        color: #1E40AF;
        border: 1px solid #BFDBFE;
    }
</style>
"""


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


def render_sidebar() -> tuple[str, str, int, int]:
    """Render configuration and Responsible AI sidebar; return (api_key, model, sample_size, batch_size)."""
    with st.sidebar:
        st.header("Configuration")

        configured_key, key_source = resolve_groq_api_key()
        if configured_key:
            st.success(f"GROQ_API_KEY loaded from `{key_source}`.")
            api_key = configured_key
        else:
            st.warning(
                "GROQ_API_KEY not found in `st.secrets` or `.env`. "
                "Add it to `.env` locally or App Secrets on Streamlit Cloud."
            )
            api_key = st.text_input(
                "Session Groq API Key (optional)",
                type="password",
                help="Used in memory for this session only; never saved to disk.",
            ).strip()

        env_model = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip()
        default_idx = SUPPORTED_MODELS.index(env_model) if env_model in SUPPORTED_MODELS else 0
        model = st.selectbox("Groq Model", options=list(SUPPORTED_MODELS), index=default_idx)

        sample_size = st.slider(
            "Theme Proposal Sample Size",
            min_value=20,
            max_value=50,
            value=36,
            step=4,
            help="Stratified sample sent to Groq to propose 5–8 themes (never sends full CSV).",
        )
        batch_size = st.slider(
            "Batch Coding Size",
            min_value=10,
            max_value=30,
            value=20,
            step=5,
            help="Number of responses classified per Groq JSON call.",
        )

        st.divider()
        st.subheader("Responsible AI & Constraints")
        st.markdown(
            "- **Privacy**: Emails, phone numbers, URLs, and IDs are scrubbed before calling Groq.\n"
            "- **No Real PII**: Do not upload confidential or personally identifiable records.\n"
            "- **Exact Math**: All counts, averages, and shares are computed strictly with `pandas`.\n"
            "- **100% Coverage**: Every answer maps to one approved theme or `'Other'`."
        )

    return api_key, model, sample_size, batch_size


def render_header() -> None:
    """Render page title and live pipeline status summary."""
    st.title("📊 Survey Response Theme Analyzer")
    st.caption(
        "Turn open-ended survey feedback into validated themes, pandas-verified counts, "
        "group comparisons, and an executive quote report."
    )

    df = st.session_state["raw_df"]
    tagged_df = st.session_state["tagged_df"]
    pills: list[str] = []

    if df is not None:
        pills.append(
            f'<span class="status-pill pill-ok">Dataset: {st.session_state["dataset_label"]} '
            f'({len(df)} rows)</span>'
        )
    else:
        pills.append('<span class="status-pill pill-warn">No dataset loaded</span>')

    if st.session_state["approved_themes"]:
        pills.append(
            f'<span class="status-pill pill-info">'
            f'{len(st.session_state["approved_themes"])} approved themes</span>'
        )

    if tagged_df is not None:
        check = verify_assignment_completeness(tagged_df, st.session_state["approved_themes"])
        if check["is_valid"]:
            pills.append(
                f'<span class="status-pill pill-ok">'
                f'Assigned: {check["assigned_rows"]}/{check["total_rows"]} (100%)</span>'
            )

    st.markdown(" ".join(pills), unsafe_allow_html=True)
    st.divider()


def render_upload_and_overview() -> None:
    """Section 1: CSV upload, schema validation, PII scrub notice, and pandas group stats."""
    st.subheader("1. Upload Survey CSV & Data Overview")

    col_upload, col_sample = st.columns([3, 1.3], vertical_alignment="bottom")
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload survey CSV (required columns: response_id, respondent_group, question, answer, satisfaction)",
            type=["csv"],
        )
    with col_sample:
        use_sample = st.button(
            "Load Sample Dataset",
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
        st.info("Upload a survey CSV file or click **Load Sample Dataset** to begin.")
        return

    redactions = st.session_state["redaction_count"]
    if redactions > 0:
        st.warning(
            f"Responsible AI PII Scrubber masked **{redactions}** potential identifying item(s) "
            "before any text is sent to Groq."
        )
    else:
        st.success("PII check complete: 0 emails, phone numbers, URLs, or ID numbers detected.")

    metrics = compute_overall_metrics(df)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Responses", f"{metrics['total_responses']}")
    k2.metric("Overall Avg Satisfaction", f"{metrics['avg_satisfaction']} / 5.0")
    k3.metric("Positive Share (≥ 4)", f"{metrics['positive_share_pct']}%")
    k4.metric("Respondent Groups", f"{metrics['group_count']}")

    group_df = compute_group_satisfaction(df)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**Satisfaction Averages by Respondent Group (pandas)**")
        st.dataframe(
            group_df.rename(
                columns={
                    "respondent_group": "Respondent Group",
                    "response_count": "Responses",
                    "avg_satisfaction": "Avg Satisfaction",
                    "min_satisfaction": "Min",
                    "max_satisfaction": "Max",
                    "positive_share_pct": "Positive (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    with right:
        fig_sat = px.bar(
            group_df,
            x="respondent_group",
            y="avg_satisfaction",
            text="avg_satisfaction",
            color="respondent_group",
            color_discrete_sequence=["#1D4ED8", "#0F766E", "#475569", "#7C3AED"],
            labels={"respondent_group": "Group", "avg_satisfaction": "Avg Score (1–5)"},
            title="Average Satisfaction by Group",
        )
        fig_sat.update_layout(showlegend=False, yaxis_range=[0, 5.4], height=290, margin=dict(t=40, b=10))
        fig_sat.update_traces(textposition="outside")
        st.plotly_chart(fig_sat, use_container_width=True)

    with st.expander("Preview Uploaded Survey Data", expanded=False):
        st.dataframe(
            df[["response_id", "respondent_group", "question", "answer", "satisfaction"]],
            use_container_width=True,
            hide_index=True,
        )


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

    st.divider()
    st.subheader("2. AI Theme Discovery & Batch Coding (Groq API)")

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
            "(only `question` and `answer`) to Groq."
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
    if verification["is_valid"]:
        st.success(
            f"Critical AI Rule Verified: **{verification['assigned_rows']} / {verification['total_rows']}** "
            f"responses assigned to exactly one approved theme or `'Other'` "
            f"(`Other` count: {verification['other_count']})."
        )
    else:
        st.error(
            f"Assignment verification failed: {verification['assigned_rows']} / {verification['total_rows']} "
            f"valid assignments. Invalid labels: {verification['invalid_themes']}"
        )
        return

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
            color_discrete_sequence=["#1D4ED8", "#0F766E", "#F59E0B", "#64748B"],
            labels={
                "theme": "Assigned Theme",
                "response_count": "Response Count",
                "respondent_group": "Respondent Group",
            },
            title="Theme Frequency by Respondent Group",
        )
        fig_freq.update_layout(
            xaxis_tickangle=-20,
            height=420,
            legend_title_text="Respondent Group",
            margin=dict(t=50, b=40),
        )
        fig_freq.update_traces(textposition="outside")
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


def main() -> None:
    """Application entrypoint."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()
    api_key, model, sample_size, batch_size = render_sidebar()
    render_header()
    render_upload_and_overview()
    render_theme_discovery_and_assignment(api_key, model, sample_size, batch_size)
    render_results_and_report(api_key, model)


if __name__ == "__main__":
    main()
