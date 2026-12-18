"""Automated tests for Survey Response Theme Analyzer (AI-37)."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from groq import APIConnectionError, AuthenticationError, RateLimitError
from streamlit.testing.v1 import AppTest

from src.data_utils import (
    DataValidationError,
    build_stratified_sample,
    collect_candidate_quotes,
    compute_group_satisfaction,
    compute_overall_metrics,
    compute_theme_summary,
    filter_responses,
    load_and_validate_csv,
    verify_assignment_completeness,
)
from src.groq_client import (
    AIServiceError,
    assign_all_themes,
    assign_themes_for_batch,
    create_groq_client,
    load_prompt,
    parse_json_response,
    propose_themes,
    write_theme_report,
)
from src.pii import redact_pii, redact_series

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "survey_responses.csv"

APPROVED_THEMES = [
    "Teaching Quality & Curriculum",
    "Campus Facilities & Infrastructure",
    "Technology & Wi-Fi Access",
    "Communication & Administration",
    "Student Support & Counseling",
    "Cafeteria & Transport Services",
    "Workload & Scheduling",
]


class _FakeCompletions:
    def __init__(self, responses: list[object]):
        self._responses = list(responses)

    def create(self, **kwargs):
        if not self._responses:
            raise AssertionError("No fake responses left")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=item))]
        )


def _make_fake_client(responses: list[object]) -> object:
    return SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions(responses)))


def test_01_sample_dataset_schema_and_minimum_rows():
    df = load_and_validate_csv(SAMPLE_CSV)
    assert len(df) >= 150
    assert set(["response_id", "respondent_group", "question", "answer", "satisfaction"]).issubset(
        df.columns
    )
    assert set(df["respondent_group"].unique()) == {"Student", "Staff", "Parent"}
    assert df["satisfaction"].between(1, 5).all()


def test_02_empty_csv_raises_clear_validation_error():
    empty_buf = BytesIO(b"")
    with pytest.raises(DataValidationError, match="empty"):
        load_and_validate_csv(empty_buf)


def test_03_missing_columns_raises_clear_validation_error():
    bad_csv = BytesIO(b"response_id,answer\nR1,Great teachers\n")
    with pytest.raises(DataValidationError, match="Missing required column"):
        load_and_validate_csv(bad_csv)


def test_04_out_of_range_satisfaction_rejected():
    bad_sat = BytesIO(
        b"response_id,respondent_group,question,answer,satisfaction\n"
        b"R1,Student,Q1,Good labs,7\n"
    )
    with pytest.raises(DataValidationError, match="1–5"):
        load_and_validate_csv(bad_sat)


def test_05_pandas_group_averages_and_overall_metrics():
    df = load_and_validate_csv(SAMPLE_CSV)
    overall = compute_overall_metrics(df)
    group_df = compute_group_satisfaction(df)

    assert overall["total_responses"] == len(df)
    assert group_df["response_count"].sum() == len(df)
    expected_student_mean = round(
        float(df[df["respondent_group"] == "Student"]["satisfaction"].mean()), 2
    )
    actual_student_mean = float(
        group_df.loc[group_df["respondent_group"] == "Student", "avg_satisfaction"].iloc[0]
    )
    assert actual_student_mean == expected_student_mean


def test_06_stratified_sample_excludes_pii_and_extra_columns():
    df = load_and_validate_csv(SAMPLE_CSV)
    sample_df = build_stratified_sample(df, sample_size=30)
    assert len(sample_df) == 30
    assert list(sample_df.columns) == ["question", "answer"]


def test_07_pii_redaction_scrubs_emails_phones_urls_and_ids():
    raw_answers = [
        "Contact me at jane.doe@example.edu or 555-234-5678 regarding Student ID: STU9942.",
        "Check https://portal.example.org/help for timetable updates.",
        "Clean feedback with zero personal details.",
    ]
    cleaned, total_hits = redact_series(raw_answers)
    assert total_hits == 4
    assert "[EMAIL_REDACTED]" in cleaned[0]
    assert "[PHONE_REDACTED]" in cleaned[0]
    assert "[ID_REDACTED]" in cleaned[0]
    assert "[URL_REDACTED]" in cleaned[1]
    assert cleaned[2] == raw_answers[2]
    assert redact_pii("").redaction_count == 0


def test_08_json_parser_handles_fences_and_rejects_invalid_json():
    fenced = '```json\n{"themes": [{"name": "Tech", "description": "Wi-Fi"}]}\n```'
    parsed = parse_json_response(fenced)
    assert parsed["themes"][0]["name"] == "Tech"

    with pytest.raises(AIServiceError, match="invalid JSON"):
        parse_json_response("{bad json")

    with pytest.raises(AIServiceError, match="empty response"):
        parse_json_response("   ")


def test_09_propose_themes_validates_5_to_8_themes():
    payload = (
        '{"themes": ['
        '{"name": "Teaching Quality & Curriculum", "description": "Lectures and labs."},'
        '{"name": "Campus Facilities & Infrastructure", "description": "Classrooms and library."},'
        '{"name": "Technology & Wi-Fi Access", "description": "Network and LMS."},'
        '{"name": "Communication & Administration", "description": "Notices and office desk."},'
        '{"name": "Cafeteria & Transport Services", "description": "Food and buses."},'
        '{"name": "Other", "description": "Should be stripped."}'
        "]}"
    )
    client = _make_fake_client([payload])
    themes = propose_themes(
        client,
        "llama-3.3-70b-versatile",
        [{"question": "Q1", "answer": "Sample answer"}],
    )
    assert 5 <= len(themes) <= 8
    assert all(t["name"].lower() != "other" for t in themes)


def test_10_edge_cases_one_word_and_multi_theme_plus_hallucination_fallback():
    batch = [
        {"response_id": "R012", "question": "Q4", "answer": "Good"},
        {
            "response_id": "R022",
            "question": "Q4",
            "answer": "Teachers are supportive, but Wi-Fi drops in the library and buses are late.",
        },
        {"response_id": "R030", "question": "Q2", "answer": "Overcrowded"},
        {"response_id": "R999", "question": "Q2", "answer": "Slow portal loading."},
    ]
    # Simulate model returning "Other" for vague 1-word "Good", single theme for multi-theme,
    # hallucinated theme name for R030 (must normalize to "Other"), and omitting R999 (retried).
    first_reply = (
        '{"assignments": ['
        '{"response_id": "R012", "theme": "Other"},'
        '{"response_id": "R022", "theme": "Technology & Wi-Fi Access"},'
        '{"response_id": "R030", "theme": "Invented Theme Name"}'
        "]}"
    )
    retry_reply = (
        '{"assignments": ['
        '{"response_id": "R999", "theme": "technology & wi-fi access"}'
        "]}"
    )
    client = _make_fake_client([first_reply, retry_reply])
    result = assign_themes_for_batch(client, "llama-3.3-70b-versatile", batch, APPROVED_THEMES)

    assert len(result) == len(batch)
    assert result["R012"] == "Other"
    assert result["R022"] == "Technology & Wi-Fi Access"
    assert result["R030"] == "Other"
    assert result["R999"] == "Technology & Wi-Fi Access"


def test_11_full_batch_completeness_and_pandas_summary():
    df = load_and_validate_csv(SAMPLE_CSV).head(25).copy()
    records = df[["response_id", "question", "answer"]].to_dict(orient="records")

    batch1_json = (
        '{"assignments": ['
        + ",".join(
            f'{{"response_id": "{r["response_id"]}", "theme": "{APPROVED_THEMES[i % len(APPROVED_THEMES)]}"}}'
            for i, r in enumerate(records[:15])
        )
        + "]}"
    )
    batch2_json = (
        '{"assignments": ['
        + ",".join(
            f'{{"response_id": "{r["response_id"]}", "theme": "{APPROVED_THEMES[i % len(APPROVED_THEMES)]}"}}'
            for i, r in enumerate(records[15:])
        )
        + "]}"
    )
    client = _make_fake_client([batch1_json, batch2_json])
    assigned_map = assign_all_themes(
        client=client,
        model="llama-3.3-70b-versatile",
        records=records,
        approved_themes=APPROVED_THEMES,
        batch_size=15,
    )
    df["assigned_theme"] = df["response_id"].map(assigned_map)
    check = verify_assignment_completeness(df, APPROVED_THEMES)
    assert check["is_valid"] is True
    assert check["assigned_rows"] == 25
    assert check["total_rows"] == 25

    summary = compute_theme_summary(df)
    assert int(summary["response_count"].sum()) == 25
    quotes = collect_candidate_quotes(df, max_per_theme=2)
    assert set(quotes.keys()) == set(df["assigned_theme"].unique())

    filtered = filter_responses(df, groups=["Student"], themes=[APPROVED_THEMES[0]])
    assert (filtered["respondent_group"] == "Student").all()


def test_12_api_error_handling_and_prompt_v2_improvement():
    with pytest.raises(AIServiceError, match="GROQ_API_KEY"):
        create_groq_client("your_groq_api_key_here")

    dummy_req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    auth_err = AuthenticationError(
        "bad key",
        response=httpx.Response(status_code=401, request=dummy_req),
        body=None,
    )
    client_auth = _make_fake_client([auth_err])
    with pytest.raises(AIServiceError, match="Authentication failed"):
        propose_themes(client_auth, "llama-3.3-70b-versatile", [{"question": "Q", "answer": "A"}])

    rate_err = RateLimitError(
        "slow down",
        response=httpx.Response(status_code=429, request=dummy_req),
        body=None,
    )
    client_rate = _make_fake_client([rate_err])
    with pytest.raises(AIServiceError, match="rate limit"):
        write_theme_report(client_rate, "llama-3.3-70b-versatile", {"themes": [{"theme": "T"}]}, {"T": ["Q"]})

    conn_err = APIConnectionError(request=dummy_req)
    client_conn = _make_fake_client([conn_err])
    with pytest.raises(AIServiceError, match="Unable to reach Groq"):
        propose_themes(client_conn, "llama-3.3-70b-versatile", [{"question": "Q", "answer": "A"}])

    v1 = load_prompt("assign_themes_v1_baseline.txt")
    v2 = load_prompt("assign_themes.txt")
    assert "One-Word" in v2 and "Multi-Theme" in v2
    assert "One-Word" not in v1


def test_13_streamlit_ui_initial_render():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=15)
    assert not at.exception
    assert not at.error
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Total Responses"] == "165"
    assert metrics["Avg Satisfaction"] == "3.18 / 5.0"
    assert metrics["Positive Share (4–5★)"] == "40.6%"


def test_14_streamlit_end_to_end_pipeline_with_mocked_groq(monkeypatch):
    sample_df = load_and_validate_csv(SAMPLE_CSV)
    proposed_payload = json.dumps(
        {
            "themes": [
                {"name": theme, "description": f"Feedback about {theme}"}
                for theme in APPROVED_THEMES[:6]
            ]
        }
    )

    def _build_batch_payload(batch_ids: list[str]) -> str:
        return json.dumps(
            {
                "assignments": [
                    {
                        "response_id": rid,
                        "theme": APPROVED_THEMES[idx % 6] if idx % 7 != 0 else "Other",
                    }
                    for idx, rid in enumerate(batch_ids)
                ]
            }
        )

    batch_size = 20
    all_ids = sample_df["response_id"].tolist()
    batch_responses = [
        _build_batch_payload(all_ids[i : i + batch_size])
        for i in range(0, len(all_ids), batch_size)
    ]
    report_md = "## Executive Summary\nMocked theme report with verbatim quote."
    fake_client = _make_fake_client([proposed_payload, *batch_responses, report_md])

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_mock_key_123456")
    monkeypatch.setattr("src.groq_client.Groq", lambda api_key: fake_client)

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py")).run(timeout=15)
    assert not at.exception

    propose_btn = next(b for b in at.button if "Propose 5–8 Themes" in b.label)
    propose_btn.click().run(timeout=15)
    assert not at.exception
    assert not at.error
    assert len(at.session_state["proposed_themes"]) == 6

    assign_btn = next(b for b in at.button if "Assign All 165 Responses" in b.label)
    assign_btn.click().run(timeout=15)
    assert not at.exception

    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Assigned Rows"] == "165 / 165"
    assert metrics["Assignment Coverage"] == "100.0%"
    assert metrics["Measured Agreement Rate (Spot Check)"] == "100.0% (20/20)"

    report_btn = next(b for b in at.button if "Generate Theme Report" in b.label)
    report_btn.click().run(timeout=15)
    assert not at.exception
    assert "Executive Summary" in at.session_state["theme_report_md"]
