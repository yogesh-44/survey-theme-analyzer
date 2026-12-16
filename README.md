# Survey Response Theme Analyzer (AI-37)

A production-ready **Streamlit + Groq API + pandas** application that transforms open-ended survey CSV responses into validated qualitative themes, pandas-computed group analytics, interactive visualizations, and an executive report with verbatim quotes.

---

## 1. Problem & Dataset Source

### Problem Statement
Survey owners collect hundreds of open-ended text responses alongside numerical satisfaction scores, making manual qualitative coding slow, inconsistent, and difficult to summarize by stakeholder group. This tool automates theme discovery, strict single-theme batch classification, and executive reporting in minutes while preserving mathematical accuracy with `pandas`.

### Dataset (`data/survey_responses.csv`)
- **Source**: Synthetic institutional campus & academic survey dataset created specifically for this project (zero real personal or confidential data).
- **Size**: **165 rows** (exceeds the 150-row minimum) across three respondent groups:
  - `Student`: 66 responses (avg satisfaction: `3.06 / 5.0`)
  - `Parent`: 50 responses (avg satisfaction: `3.40 / 5.0`)
  - `Staff`: 49 responses (avg satisfaction: `3.12 / 5.0`)
  - Overall average satisfaction: `3.18 / 5.0`
- **Schema**: `response_id`, `respondent_group`, `question`, `answer`, `satisfaction` (1–5).
- **Included Edge Cases**: 8 one-word answers (e.g., `"Good"`, `"Overcrowded"`, `"Slow"`) and multiple multi-theme answers (e.g., combining teaching praise with Wi-Fi and bus complaints).

---

## 2. AI Workflow & Prompts

All prompts live under `prompts/` and are loaded directly by `src/groq_client.py`:

1. **CSV Validation & PII Scrubbing (`src/data_utils.py`, `src/pii.py`)**
   - Validates required columns, unique `response_id`, non-empty `answer`, and numeric `satisfaction` in `1–5`.
   - Scrubs emails, phone numbers, URLs, and explicit ID strings before any text leaves the app.
   - Computes overall and group satisfaction averages strictly with `pandas`.

2. **Theme Discovery (`prompts/propose_themes.txt`)**
   - Sends only a stratified sample (`question` and redacted `answer`, default 36 rows) — **never the full CSV**.
   - Returns 5–8 distinct themes in strict JSON. Users review, edit, and approve the theme list in the UI before coding begins.

3. **Batch Theme Coding (`prompts/assign_themes.txt`)**
   - Processes responses in configurable batches (default 20 rows), sending only `response_id`, `question`, and redacted `answer`.
   - Requests strict JSON (`response_format={"type": "json_object"}`).
   - **Critical AI Rule Enforcement**: Every label is validated against `approved_themes + ["Other"]`. Missing IDs are retried once and defaulted to `"Other"` if still absent; hallucinated theme names map to `"Other"`. `verify_assignment_completeness()` verifies `assigned_rows == total_rows` (`100%`).

4. **Executive Theme Report (`prompts/write_report.txt`)**
   - All counts, shares (%), and satisfaction averages are computed strictly with `pandas` and passed as read-only JSON stats alongside up to 5 redacted candidate quotes per theme.
   - Groq drafts an executive Markdown report selecting **one verbatim quote per theme**.

---

## 3. Model Used

- **Primary Model**: `llama-3.3-70b-versatile` (via official `groq` Python SDK)
- **Selectable Alternatives in UI**: `llama-3.1-8b-instant`, `meta-llama/llama-4-scout-17b-16e-instruct`

---

## 4. Test Results (Pass / Fail)

Detailed test records are maintained in [`test-log.md`](test-log.md).

- **Verified Locally (Python 3.13.7)**:
  - Syntax compilation (`py_compile`) across all 6 Python modules: **PASS**
  - Dataset schema, 165-row count, 1–5 score range, and pandas group means: **PASS**
  - PII scrubber detection (`4/4` synthetic PII patterns) and zero false positives across all 165 rows: **PASS**
  - Prompt template & v1→v2 edge-case rule checks: **PASS**
- **Automated `pytest` Suite (`tests/test_analyzer.py`)**: 12 unit/integration tests covering empty/malformed CSVs, pandas math, PII redaction, JSON fence parsing, edge cases (one-word & multi-theme), completeness checks, and Groq error handling (run `pytest -v` after installing `requirements.txt`).

---

## 5. Improvement & Re-Test

- **Baseline vs. Improved Prompt**: `prompts/assign_themes_v1_baseline.txt` lacked explicit rules for vague one-word responses and multi-topic answers. `prompts/assign_themes.txt` added explicit disambiguation rules for one-word answers (map generic praise like `"Good"` to `"Other"`) and multi-theme answers (select the single dominant actionable issue) plus exact string matching.
- **Additional Fixes Verified by Re-Testing**:
  - Normalized `data/survey_responses.csv` with RFC 4180 CSV quoting after an initial parser test caught unquoted commas in survey questions.
  - Refined the ID regex in `src/pii.py` after re-testing on the 165-row dataset caught false positives on words starting with `reg` (e.g., `"regular"`, `"registration"`), bringing false positives from `9` down to `0`.

---

## 6. Responsible AI Checks

- **No Hardcoded Secrets**: `GROQ_API_KEY` is read exclusively from `st.secrets` or `.env` (`.env` and `.streamlit/secrets.toml` are gitignored; `.env.example` provides the template).
- **Automated PII Redaction**: `src/pii.py` masks emails, phone numbers, URLs, and ID numbers prior to Groq API calls and displays the redaction count in the UI.
- **Zero Real Personal Data**: `data/survey_responses.csv` is 100% synthetic with no names, emails, or confidential information.
- **Deterministic Math**: All totals, group averages, percentages, and filters run exclusively in `pandas`, never via LLM arithmetic.
- **20-Row Human-AI Agreement Audit**: Included directly in Tab 4 (`✅ 20-Row QA Audit`) of `app.py` to spot-check 20 coded assignments and measure human agreement rate.

---

## 7. Running Locally & Deployment

### Local Setup
```bash
git clone <your-repo-url>
cd survey-theme-analyzer
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY inside .env
streamlit run app.py
```

### Run Automated Tests
```bash
pytest -v
```

### Live App Link (Streamlit Community Cloud)
- **Live URL**: `[Add your Streamlit Community Cloud URL after deployment]`
- **Deployment Steps**:
  1. Push this repository to GitHub (verify `.env` is NOT committed).
  2. In [Streamlit Community Cloud](https://share.streamlit.io/), create a new app pointing to `app.py`.
  3. Under **App Settings → Secrets**, add:
     ```toml
     GROQ_API_KEY = "gsk_your_actual_key_here"
     ```
  4. Deploy and click **Load Sample Dataset** to run end-to-end on `data/survey_responses.csv`.
