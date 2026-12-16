"""Groq API client, prompt loading, strict JSON parsing, and batch theme coding."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from groq import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

DEFAULT_MODEL = "llama-3.3-70b-versatile"
SUPPORTED_MODELS: tuple[str, ...] = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
)

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class AIServiceError(RuntimeError):
    """User-friendly wrapper for Groq API, JSON parsing, or empty response failures."""


def create_groq_client(api_key: str) -> Groq:
    """Instantiate a Groq SDK client after verifying a non-empty key."""
    key = (api_key or "").strip()
    if not key or key == "your_groq_api_key_here":
        raise AIServiceError(
            "GROQ_API_KEY is missing or still set to the placeholder value. "
            "Configure it in .env or Streamlit Secrets before running analysis."
        )
    return Groq(api_key=key)


def load_prompt(filename: str) -> str:
    """Read a prompt template from prompts/."""
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise AIServiceError(f"Required prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from LLM output, stripping optional code fences."""
    if not raw_text or not raw_text.strip():
        raise AIServiceError("The Groq model returned an empty response.")

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise AIServiceError(
            f"Model returned invalid JSON ({exc.msg} at pos {exc.pos}). Please retry."
        ) from exc

    if not isinstance(parsed, dict):
        raise AIServiceError("Model JSON output must be a JSON object.")
    return parsed


def _call_groq_chat(
    client: Groq,
    model: str,
    prompt_text: str,
    json_mode: bool = True,
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> str:
    """Execute a Groq chat completion with clean exception mapping."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    try:
        response = client.chat.completions.create(**kwargs)
    except AuthenticationError as exc:
        raise AIServiceError(
            "Authentication failed with Groq API. Check that your GROQ_API_KEY is valid."
        ) from exc
    except RateLimitError as exc:
        raise AIServiceError(
            "Groq API rate limit reached. Wait a few seconds and retry or reduce batch size."
        ) from exc
    except APIConnectionError as exc:
        raise AIServiceError(
            "Unable to reach Groq API servers. Check your internet connection and retry."
        ) from exc
    except APIError as exc:
        raise AIServiceError(f"Groq API returned an error: {exc}") from exc
    except Exception as exc:
        raise AIServiceError(f"Unexpected error calling Groq API: {exc}") from exc

    if not response.choices:
        raise AIServiceError("Groq API returned no completion choices.")

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise AIServiceError("Groq API returned empty message content.")
    return content


def propose_themes(
    client: Groq,
    model: str,
    sample_records: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Propose 5–8 distinct themes from a sample of survey answers."""
    if not sample_records:
        raise AIServiceError("Cannot propose themes from an empty sample.")

    template = load_prompt("propose_themes.txt")
    prompt = template.replace(
        "{sample_json}",
        json.dumps(sample_records, ensure_ascii=False, indent=2),
    )
    raw = _call_groq_chat(client, model, prompt, json_mode=True, temperature=0.25, max_tokens=1200)
    data = parse_json_response(raw)

    raw_themes = data.get("themes")
    if not isinstance(raw_themes, list) or not raw_themes:
        raise AIServiceError("Model response did not include a valid 'themes' list.")

    cleaned: list[dict[str, str]] = []
    seen_lower: set[str] = set()
    for item in raw_themes:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        desc = str(item.get("description", "")).strip()
        if not name or name.lower() == "other":
            continue
        if name.lower() in seen_lower:
            continue
        seen_lower.add(name.lower())
        cleaned.append({"name": name, "description": desc})

    if len(cleaned) < 5:
        raise AIServiceError(
            f"Expected 5–8 proposed themes, but received only {len(cleaned)}. Please retry."
        )
    return cleaned[:8]


def _normalize_theme_label(candidate: str, approved_themes: list[str]) -> str:
    """Map an LLM theme label strictly to an exact approved theme name or 'Other'."""
    text = (candidate or "").strip()
    if not text or text.lower() == "other":
        return "Other"

    lookup = {theme.lower(): theme for theme in approved_themes}
    return lookup.get(text.lower(), "Other")


def assign_themes_for_batch(
    client: Groq,
    model: str,
    batch_records: list[dict[str, str]],
    approved_themes: list[str],
    prompt_filename: str = "assign_themes.txt",
) -> dict[str, str]:
    """Assign exactly one approved theme (or 'Other') to every response_id in a batch."""
    if not batch_records:
        return {}

    template = load_prompt(prompt_filename)
    prompt = (
        template.replace("{themes_json}", json.dumps(approved_themes, ensure_ascii=False))
        .replace("{batch_json}", json.dumps(batch_records, ensure_ascii=False, indent=2))
    )
    raw = _call_groq_chat(client, model, prompt, json_mode=True, temperature=0.0, max_tokens=2048)
    data = parse_json_response(raw)

    assignments = data.get("assignments")
    if not isinstance(assignments, list):
        raise AIServiceError("Batch assignment JSON is missing the 'assignments' array.")

    batch_ids = [rec["response_id"] for rec in batch_records]
    batch_id_set = set(batch_ids)
    mapped: dict[str, str] = {}

    for entry in assignments:
        if not isinstance(entry, dict):
            continue
        rid = str(entry.get("response_id", "")).strip()
        if rid in batch_id_set and rid not in mapped:
            mapped[rid] = _normalize_theme_label(str(entry.get("theme", "")), approved_themes)

    # Retry once for any response_ids omitted by the model
    missing_records = [rec for rec in batch_records if rec["response_id"] not in mapped]
    if missing_records:
        retry_prompt = (
            template.replace("{themes_json}", json.dumps(approved_themes, ensure_ascii=False))
            .replace("{batch_json}", json.dumps(missing_records, ensure_ascii=False, indent=2))
        )
        try:
            retry_raw = _call_groq_chat(
                client, model, retry_prompt, json_mode=True, temperature=0.0, max_tokens=1024
            )
            retry_data = parse_json_response(retry_raw)
            for entry in retry_data.get("assignments", []):
                if isinstance(entry, dict):
                    rid = str(entry.get("response_id", "")).strip()
                    if rid in batch_id_set and rid not in mapped:
                        mapped[rid] = _normalize_theme_label(
                            str(entry.get("theme", "")), approved_themes
                        )
        except AIServiceError:
            pass

    # Deterministic fallback guarantees 100% row assignment completeness
    for rid in batch_ids:
        mapped.setdefault(rid, "Other")

    return mapped


def assign_all_themes(
    client: Groq,
    model: str,
    records: list[dict[str, str]],
    approved_themes: list[str],
    batch_size: int = 20,
    prompt_filename: str = "assign_themes.txt",
    on_batch_progress: Callable[[int, int], None] | None = None,
) -> dict[str, str]:
    """Process all responses in batches and guarantee an assignment for every response_id."""
    if not records:
        raise AIServiceError("No survey records provided for theme assignment.")
    if not approved_themes:
        raise AIServiceError("At least one approved theme is required before assignment.")

    all_assignments: dict[str, str] = {}
    total_batches = (len(records) + batch_size - 1) // batch_size

    for idx in range(total_batches):
        start = idx * batch_size
        batch = records[start : start + batch_size]
        batch_result = assign_themes_for_batch(
            client=client,
            model=model,
            batch_records=batch,
            approved_themes=approved_themes,
            prompt_filename=prompt_filename,
        )
        all_assignments.update(batch_result)
        if on_batch_progress is not None:
            on_batch_progress(idx + 1, total_batches)

    return all_assignments


def write_theme_report(
    client: Groq,
    model: str,
    stats_payload: dict[str, Any],
    quotes_payload: dict[str, list[str]],
) -> str:
    """Generate a Markdown theme report with one representative quote per theme."""
    if not stats_payload.get("themes"):
        raise AIServiceError("Cannot generate a theme report without computed theme statistics.")

    template = load_prompt("write_report.txt")
    prompt = (
        template.replace("{stats_json}", json.dumps(stats_payload, ensure_ascii=False, indent=2))
        .replace("{quotes_json}", json.dumps(quotes_payload, ensure_ascii=False, indent=2))
    )
    report_md = _call_groq_chat(
        client, model, prompt, json_mode=False, temperature=0.3, max_tokens=2048
    )
    return report_md.strip()
