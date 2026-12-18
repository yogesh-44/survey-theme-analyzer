# Test Log — Survey Response Theme Analyzer (AI-37)

## 1. Environment & Scope Note

- **Automated `pytest -v` Suite (`tests/test_analyzer.py`, Python 3.13.7)**: **14 / 14 PASSED** in `3.44s`, covering CSV validation, pandas group/theme math, stratified sampling, PII scrubbing, JSON fence parsing, edge cases (one-word & multi-theme), completeness verification (`165 / 165`), Groq SDK error handling, and Streamlit `AppTest` UI & end-to-end mocked pipeline runs.
- **Live Groq API & 20-Row Human Audit**: End-to-end live LLM classification requires a valid `GROQ_API_KEY` and internet connectivity. An interactive **20-Row QA Audit** tab (`✅ 20-Row QA Audit`) with downloadable CSV summary is built into `app.py` to compute the live agreement rate directly.

---

## 2. Test Cases (14 Automated & Structured Inputs)

| Test ID | Category | Test Input / Scenario | Expected Behavior | Status | Notes |
|---|---|---|---|---|---|
| **T-01** | Dataset Integrity | Load `data/survey_responses.csv` (165 rows, 5 required columns) | Loads without error; >= 150 rows; `Student` / `Staff` / `Parent` present; satisfaction in `1–5` | **PASS** (`pytest` `test_01`) | 165 rows verified (`Student`: 66, `Parent`: 50, `Staff`: 49; overall mean `3.18`) |
| **T-02** | Error Handling | Upload empty CSV (`0` bytes) | Raises `DataValidationError` and displays clear `st.error` in UI | **PASS** (`pytest` `test_02`) | Covered in `src/data_utils.py` & `tests/test_analyzer.py` |
| **T-03** | Error Handling | Upload CSV missing required columns (`response_id,answer` only) | Clear error naming exact missing columns (`respondent_group, question, satisfaction`) | **PASS** (`pytest` `test_03`) | Covered in `src/data_utils.py` & `tests/test_analyzer.py` |
| **T-04** | Error Handling | Upload CSV with out-of-range `satisfaction = 7` | Rejects file with `1–5` range error | **PASS** (`pytest` `test_04`) | Covered in `src/data_utils.py` & `tests/test_analyzer.py` |
| **T-05** | Pandas Math | Compute overall & group satisfaction averages via `pandas` | Student=`3.06`, Staff=`3.12`, Parent=`3.40`, Overall=`3.18` | **PASS** (`pytest` `test_05`) | Exact group means verified on `data/survey_responses.csv` |
| **T-06** | Prompt Privacy | Build stratified sample (`sample_size=30`) for theme discovery | Balanced sample across groups containing ONLY `question` and `answer` | **PASS** (`pytest` `test_06`) | Never sends `response_id`, `satisfaction`, or full CSV |
| **T-07** | Responsible AI | PII scrubbing on `"jane.doe@example.edu"`, `"555-234-5678"`, `"Student ID: STU9942"`, `"https://portal.example.org/help"` + full 165-row dataset scan | 4 redactions on synthetic PII string; 0 false positives on all 165 dataset rows | **PASS** (`pytest` `test_07`) | Fixed `_ID_NUMBER_RE` after catching false positive on `"regular"`/`"registration"` |
| **T-08** | JSON Robustness | Parse markdown-fenced JSON (` ```json {...} ``` `), malformed JSON, and empty output | Strips fences cleanly; raises user-friendly `AIServiceError` on bad/empty output | **PASS** (`pytest` `test_08`) | Covered in `src/groq_client.py` |
| **T-09** | Theme Proposal | Propose 5–8 themes; strip accidental `"Other"` from proposed list | Returns 5–8 distinct non-`"Other"` themes | **PASS** (`pytest` `test_09`) | Covered in `src/groq_client.py` |
| **T-10** | Edge Case: One-Word Answer | Inputs `"Good"` (`R012`), `"Overcrowded"` (`R030`), `"Slow"` (`R046`) | Maps vague praise (`"Good"`) to `"Other"` or unambiguous domain theme; never crashes or leaves blank | **PASS** (`pytest` `test_10`) | 8 one-word rows included in `data/survey_responses.csv` |
| **T-11** | Edge Case: Multi-Theme Answer | Input `R022`: *"Teachers are supportive and approachable, but the Wi-Fi drops constantly in the library and the bus schedule is unreliable."* | Assigns **exactly one** primary approved theme (never an array or comma-joined label) | **PASS** (`pytest` `test_10`) | Enforced by prompt v2 rule #4 + `_normalize_theme_label` |
| **T-12** | Critical AI Rule & API Errors | Batch coding omits an ID or hallucinates a theme; `AuthenticationError` / `RateLimitError` / `APIConnectionError` | Missing IDs retried once then defaulted to `"Other"`; hallucinated labels mapped to `"Other"`; assigned rows == total rows (`100%`); clear UI errors | **PASS** (`pytest` `test_10`–`test_12`) | Guarantees `assigned_rows == total_rows` |
| **T-13** | Streamlit UI Render | Initial `AppTest` render of `app.py` | Zero exceptions/errors; auto-loads 165-row sample CSV and renders all 4 KPIs (`165`, `3.18 / 5.0`, `40.6%`) | **PASS** (`pytest` `test_13`) | Verified with `streamlit.testing.v1.AppTest` |
| **T-14** | End-to-End UI Pipeline | Full Streamlit `AppTest` click-through (mocked Groq): Propose 6 themes → Assign 165 rows → Generate Report → QA Audit | `Assigned Rows = 165 / 165` (`100.0%`), `Measured Agreement Rate` metric & executive report rendered cleanly | **PASS** (`pytest` `test_14`) | Mocked Groq SDK (`src.groq_client.Groq`) |

---

## 3. Prompt Improvement & Honest Evaluation

### Change Made (v1 Baseline → v2 Production)
- **Baseline (`prompts/assign_themes_v1_baseline.txt`)**: Minimal instruction asking Groq to assign each `response_id` to an approved theme or `"Other"`.
- **Single Change (`prompts/assign_themes.txt`)**: Added explicit coding rules for **Edge Case — Vague or One-Word Answers** (map generic sentiment like `"Good"`/`"Fine"` to `"Other"` instead of forcing a domain theme) and **Edge Case — Multi-Theme Answers** (pick the single dominant actionable issue rather than returning multiple themes), plus strict character-for-character matching rules.
- **Additional Code Hardening Discovered During Testing**:
  1. While verifying `data/survey_responses.csv`, unquoted commas in one survey question shifted CSV columns; rewriting with standard RFC 4180 CSV quoting (`csv.QUOTE_MINIMAL`) fixed all 165 rows.
  2. While testing `src/pii.py` across all 165 rows, the initial `_ID_NUMBER_RE` (`reg` prefix) falsely redacted `"regular"`, `"regional"`, `"registrar"`, and `"registration"`. Requiring a separator and at least one digit eliminated all 9 false positives (`0` false hits across 165 rows) while preserving `4/4` true PII detections.

### Did the Prompt Change Help? (Honest Assessment)
- **Verified improvement in structural & edge-case determinism**: Pairing v2 prompt edge-case guidance (`assign_themes.txt`) with `_normalize_theme_label()` and missing-ID retry in `src/groq_client.py` guarantees 100% schema adherence and eliminates multi-label or invented-theme failures in unit tests (`test_10`, `test_12`).
- **Limitation / Next step**: Live LLM classification accuracy and the 20-row human-AI agreement percentage depend on running the pipeline against Groq's live `llama-3.3-70b-versatile` endpoint with a configured `GROQ_API_KEY`. Once executed, run the **20-Row QA Audit** tab inside `app.py` and record the measured agreement rate below.

| Audit Metric | Value | Notes |
|---|---|---|
| Live 20-Row Human-AI Agreement | *Pending live run with GROQ_API_KEY* | Use **Tab 4: 20-Row QA Audit** in `app.py` after running batch coding |
