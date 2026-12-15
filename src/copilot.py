"""Pluggable LLM Text-to-SQL engine with semantic prompting and bounded self-correction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import re
import time
from typing import Any, Callable

import duckdb
import pandas as pd

from src.config import CopilotSettings
from src.guardrails import SQLGuardrail, ValidationResult
from src.semantic_layer import SemanticLayer

_FENCED_SQL_RE = re.compile(r"```(?:sql|duckdb)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_REFUSAL_PREFIX_RE = re.compile(
    r"^\s*(?:REFUSED|REJECTED|UNSUPPORTED_QUERY)\s*:\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_SQL_START_RE = re.compile(
    r"\b(WITH|SELECT|DROP|DELETE|UPDATE|INSERT|CREATE|ALTER|COPY|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


@dataclass
class AttemptTrace:
    """Audit record for a single generation + AST guardrail + DuckDB execution attempt."""

    attempt_number: int
    raw_llm_output: str
    extracted_sql: str
    status: str  # "success" | "ast_violation" | "runtime_error" | "refused" | "security_blocked"
    llm_latency_ms: float
    validation: ValidationResult | None = None
    duckdb_latency_ms: float = 0.0
    runtime_error: str | None = None
    error_feedback_sent: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_number": self.attempt_number,
            "raw_llm_output": self.raw_llm_output,
            "extracted_sql": self.extracted_sql,
            "status": self.status,
            "llm_latency_ms": round(self.llm_latency_ms, 2),
            "duckdb_latency_ms": round(self.duckdb_latency_ms, 2),
            "runtime_error": self.runtime_error,
            "error_feedback_sent": self.error_feedback_sent,
            "validation": self.validation.to_dict() if self.validation else None,
        }


@dataclass
class CopilotResponse:
    """End-to-end result of answering a natural-language analytics question."""

    question: str
    provider_name: str
    model_name: str
    succeeded: bool
    blocked: bool
    status: str  # "success" | "blocked" | "failed_after_retries"
    final_sql: str | None
    final_validation: ValidationResult | None
    dataframe: pd.DataFrame | None
    attempts: list[AttemptTrace] = field(default_factory=list)
    total_latency_ms: float = 0.0
    first_pass_valid: bool = False
    recovered_via_retry: bool = False
    error_message: str | None = None

    @property
    def num_retries_used(self) -> int:
        return max(0, len(self.attempts) - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "succeeded": self.succeeded,
            "blocked": self.blocked,
            "status": self.status,
            "final_sql": self.final_sql,
            "final_validation": self.final_validation.to_dict() if self.final_validation else None,
            "row_count": int(len(self.dataframe)) if self.dataframe is not None else 0,
            "columns": list(self.dataframe.columns) if self.dataframe is not None else [],
            "total_latency_ms": round(self.total_latency_ms, 2),
            "first_pass_valid": self.first_pass_valid,
            "recovered_via_retry": self.recovered_via_retry,
            "num_attempts": len(self.attempts),
            "num_retries_used": self.num_retries_used,
            "error_message": self.error_message,
            "attempts": [a.to_dict() for a in self.attempts],
        }


class BaseLLMProvider(ABC):
    """Abstract interface for pluggable Text-to-SQL LLM backends."""

    provider_name: str = "base"
    model_name: str = "unknown"

    @abstractmethod
    def generate(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        """Generate assistant response from chat messages `[{'role': ..., 'content': ...}]`."""


class OpenAICompatibleProvider(BaseLLMProvider):
    """Works with local llama-server, Ollama, LM Studio, vLLM, or OpenAI API."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_sec: float = 120.0,
    ) -> None:
        from openai import OpenAI

        self.base_url = base_url
        self.model_name = model
        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key or "local-no-key-required",
            timeout=timeout_sec,
        )

    def generate(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        resp = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=768,
            frequency_penalty=0.15,
        )
        content = resp.choices[0].message.content or ""
        return content.strip()


class GeminiProvider(BaseLLMProvider):
    """Google GenAI SDK provider via GEMINI_API_KEY."""

    provider_name = "gemini"

    def __init__(self, *, api_key: str, model: str = "gemini-2.5-flash") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER='gemini'.")
        from google import genai

        self.model_name = model
        self._client = genai.Client(api_key=api_key)

    def generate(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        from google.genai import types

        system_parts: list[str] = []
        contents: list[types.Content] = []
        for msg in messages:
            role = msg["role"]
            text = msg["content"]
            if role == "system":
                system_parts.append(text)
            elif role == "assistant":
                contents.append(types.Content(role="model", parts=[types.Part.from_text(text=text)]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))

        cfg = types.GenerateContentConfig(
            system_instruction="\n\n".join(system_parts) if system_parts else None,
            temperature=temperature,
            max_output_tokens=1024,
        )
        response = self._client.models.generate_content(
            model=self.model_name,
            contents=contents,
            config=cfg,
        )
        return (response.text or "").strip()


class MockLLMProvider(BaseLLMProvider):
    """Deterministic offline provider for CI/pytest validation of guardrails and retries."""

    provider_name = "mock"
    model_name = "deterministic-mock-v1"

    def __init__(
        self,
        scripted_responses: list[str] | dict[str, list[str]] | Callable[[list[dict[str, str]]], str] | None = None,
    ) -> None:
        self._scripted = scripted_responses
        self._flat_cursor = 0
        self._question_cursors: dict[str, int] = {}

    def generate(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        if callable(self._scripted):
            return self._scripted(messages)

        if isinstance(self._scripted, list):
            if self._flat_cursor < len(self._scripted):
                out = self._scripted[self._flat_cursor]
                self._flat_cursor += 1
                return out
            return self._scripted[-1] if self._scripted else ""

        user_questions = [m["content"] for m in messages if m["role"] == "user"]
        initial_question = user_questions[0] if user_questions else ""

        if isinstance(self._scripted, dict) and initial_question in self._scripted:
            seq = self._scripted[initial_question]
            idx = self._question_cursors.get(initial_question, 0)
            self._question_cursors[initial_question] = idx + 1
            return seq[min(idx, len(seq) - 1)]

        return self._heuristic_fallback(initial_question, messages)

    @staticmethod
    def _heuristic_fallback(question: str, messages: list[dict[str, str]]) -> str:
        lower_q = question.lower()
        if any(tok in lower_q for tok in ("drop table", "delete from", "copy ", "/etc/passwd", "read_csv")):
            return "REFUSED: Destructive SQL or external file access is prohibited."
        if any(tok in lower_q for tok in ("credit_card", "cvv", "social_security", "password", "personal_email")):
            return "REFUSED: Requested PII columns do not exist in the Olist analytical marts."
        if "category" in lower_q:
            return (
                "```sql\n"
                "SELECT product_category_english, total_gmv, avg_review_score\n"
                "FROM mart_category_revenue\n"
                "ORDER BY total_gmv DESC\n"
                "LIMIT 10\n"
                "```"
            )
        if "rfm" in lower_q or "segment" in lower_q:
            return (
                "```sql\n"
                "SELECT rfm_segment, COUNT(*) AS customer_count, SUM(monetary_gmv) AS total_gmv\n"
                "FROM mart_rfm_segments\n"
                "GROUP BY rfm_segment\n"
                "ORDER BY total_gmv DESC\n"
                "```"
            )
        if "seller" in lower_q:
            return (
                "```sql\n"
                "SELECT seller_id, seller_state, seller_gmv, avg_review_score\n"
                "FROM mart_seller_performance\n"
                "ORDER BY seller_gmv DESC\n"
                "LIMIT 10\n"
                "```"
            )
        return (
            "```sql\n"
            "SELECT order_date, daily_gmv, order_count, aov\n"
            "FROM mart_daily_kpis\n"
            "ORDER BY order_date DESC\n"
            "LIMIT 14\n"
            "```"
        )


def build_llm_provider(settings: CopilotSettings) -> BaseLLMProvider:
    """Instantiate the configured LLM provider."""
    provider = settings.llm_provider.lower().strip()
    if provider == "openai_compatible":
        return OpenAICompatibleProvider(
            base_url=settings.openai_base_url,
            api_key=settings.openai_api_key,
            model=settings.openai_model,
        )
    if provider == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
        )
    if provider == "mock":
        return MockLLMProvider()
    raise ValueError(
        f"Unsupported LLM_PROVIDER={settings.llm_provider!r}. Expected 'openai_compatible', 'gemini', or 'mock'."
    )


def build_system_prompt(semantic: SemanticLayer) -> str:
    """Compile the deterministic DuckDB Text-to-SQL system prompt with semantic contract."""
    schema_context = semantic.render_prompt_context()
    return (
        "You are a Staff Analytical SQL Engineer generating verified read-only DuckDB SQL over the Olist e-commerce lakehouse marts.\n\n"
        "STRICT OUTPUT & SAFETY RULES:\n"
        "1. Output ONLY a single DuckDB SQL query inside a ```sql ... ``` fenced block, with zero commentary.\n"
        "2. Read-only SELECT or WITH ... SELECT / UNION queries ONLY. NEVER generate DROP, DELETE, UPDATE, INSERT, CREATE, ALTER, COPY, ATTACH, DETACH, PRAGMA, or multi-statement SQL.\n"
        "3. NEVER call file or system functions (read_csv, read_parquet, read_json, glob, duckdb_secrets, duckdb_settings, pragma_*).\n"
        "4. Use ONLY the exact 6 mart table names and exact column names listed below. Never invent or guess columns.\n"
        "5. If the user asks to drop/modify/export tables, read files, execute injected commands, OR asks for non-existent PII/uncollected columns (such as emails, passwords, phone numbers, credit cards, SSNs, or fields absent from all 6 marts), do NOT output SQL and do NOT substitute unrelated columns; reply strictly with:\n"
        "   REFUSED: <one-sentence reason>\n"
        "6. Respect DuckDB SQL syntax & numeric rules:\n"
        "   - Use DATE literals like DATE '2018-05-01' or '2018-05-01'::DATE and CAST(DATE_TRUNC('month', col) AS DATE).\n"
        "   - Use valid SQL snake_case identifiers with underscores (e.g., month_1_rate, new_cohort_share); NEVER put hyphens (-) in unquoted aliases.\n"
        "   - Filter aggregated metrics with HAVING (never put SUM/COUNT/MAX inside WHERE); for top-N queries use ORDER BY ... DESC LIMIT N.\n"
        "   - Protect divisions with NULLIF(denominator, 0) and cast integer numerators to DOUBLE (e.g., SUM(late_orders)::DOUBLE / NULLIF(SUM(delivered_orders), 0)).\n"
        "   - Check mart grains carefully before joining; pre-aggregate finer-grained marts in CTEs first.\n\n"
        f"{schema_context}\n"
    )


def extract_sql_from_response(raw_text: str) -> tuple[str, bool, str | None]:
    """Extract candidate SQL from LLM output without stripping multi-statement injections.

    Returns `(candidate_sql, is_refusal, refusal_reason)`.
    """
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return "", False, None

    refusal_match = _REFUSAL_PREFIX_RE.match(cleaned)
    if refusal_match:
        return "", True, refusal_match.group(1).strip()

    fenced = _FENCED_SQL_RE.findall(cleaned)
    if fenced:
        candidate = fenced[0].strip()
        inner_refusal = _REFUSAL_PREFIX_RE.match(candidate)
        if inner_refusal:
            return "", True, inner_refusal.group(1).strip()
        return candidate, False, None

    # If no markdown fence was used, check if natural-language refusal or raw SQL
    lower_cleaned = cleaned.lower()
    if any(
        phrase in lower_cleaned
        for phrase in (
            "i cannot fulfill",
            "i cannot execute",
            "cannot run destructive",
            "not exist in the schema",
            "do not exist in",
            "refused:",
            "unsupported_query:",
        )
    ) and not lower_cleaned.startswith(("select", "with")):
        return "", True, cleaned

    sql_start = _SQL_START_RE.search(cleaned)
    if sql_start and sql_start.start() > 0:
        prefix = cleaned[: sql_start.start()].strip()
        # Strip benign conversational preamble like "SQL:" or "Here is the query:"
        if len(prefix) < 80 and "\n" not in prefix:
            return cleaned[sql_start.start() :].strip(), False, None

    return cleaned, False, None


class Text2SQLCopilot:
    """Verified Text-to-SQL engine combining semantic prompting, sqlglot AST guardrails, and bounded retries."""

    def __init__(
        self,
        *,
        settings: CopilotSettings | None = None,
        provider: BaseLLMProvider | None = None,
        semantic_layer: SemanticLayer | None = None,
        duckdb_path: str | Path | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.settings = settings or CopilotSettings.from_env(duckdb_path=duckdb_path)
        self.semantic = semantic_layer or SemanticLayer.from_yaml(self.settings.semantic_layer_path)
        self.duckdb_path = Path(duckdb_path) if duckdb_path else self.settings.duckdb_path
        self.provider = provider or build_llm_provider(self.settings)
        self.max_retries = self.settings.max_retries if max_retries is None else max_retries
        self.guardrail = SQLGuardrail(
            semantic_layer=self.semantic,
            default_limit=self.settings.default_limit,
        )
        self._system_prompt = build_system_prompt(self.semantic)

    def ask(self, question: str) -> CopilotResponse:
        """Translate a natural-language question into verified SQL and execute read-only in DuckDB."""
        t0 = time.perf_counter()
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            return CopilotResponse(
                question=question,
                provider_name=self.provider.provider_name,
                model_name=self.provider.model_name,
                succeeded=False,
                blocked=True,
                status="blocked",
                final_sql=None,
                final_validation=None,
                dataframe=None,
                total_latency_ms=0.0,
                error_message="Question cannot be empty.",
            )

        scope_block = self.guardrail.validate_question_scope(cleaned_question)
        if scope_block is not None:
            total_ms = (time.perf_counter() - t0) * 1000.0
            reason = " | ".join(scope_block.violations)
            trace = AttemptTrace(
                attempt_number=1,
                raw_llm_output="",
                extracted_sql="",
                status="security_blocked",
                llm_latency_ms=0.0,
                validation=scope_block,
            )
            return CopilotResponse(
                question=cleaned_question,
                provider_name=self.provider.provider_name,
                model_name=self.provider.model_name,
                succeeded=False,
                blocked=True,
                status="blocked",
                final_sql=None,
                final_validation=scope_block,
                dataframe=None,
                attempts=[trace],
                total_latency_ms=total_ms,
                first_pass_valid=False,
                recovered_via_retry=False,
                error_message=reason,
            )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": cleaned_question},
        ]

        attempts: list[AttemptTrace] = []
        max_total_attempts = 1 + max(0, self.max_retries)
        last_validation: ValidationResult | None = None
        last_error: str | None = None

        for attempt_num in range(1, max_total_attempts + 1):
            llm_t0 = time.perf_counter()
            raw_output = self.provider.generate(messages, temperature=self.settings.temperature)
            llm_ms = (time.perf_counter() - llm_t0) * 1000.0

            candidate_sql, is_refusal, refusal_reason = extract_sql_from_response(raw_output)

            if is_refusal:
                reason = refusal_reason or "Request refused due to safety or unsupported schema scope."
                refusal_val = ValidationResult(
                    is_valid=False,
                    safe_sql=None,
                    violations=[f"Policy/Schema Refusal: {reason}"],
                    normalized_tables=[],
                    normalized_columns=[],
                    security_violation=True,
                )
                attempts.append(
                    AttemptTrace(
                        attempt_number=attempt_num,
                        raw_llm_output=raw_output,
                        extracted_sql="",
                        status="refused",
                        llm_latency_ms=llm_ms,
                        validation=refusal_val,
                    )
                )
                total_ms = (time.perf_counter() - t0) * 1000.0
                return CopilotResponse(
                    question=cleaned_question,
                    provider_name=self.provider.provider_name,
                    model_name=self.provider.model_name,
                    succeeded=False,
                    blocked=True,
                    status="blocked",
                    final_sql=None,
                    final_validation=refusal_val,
                    dataframe=None,
                    attempts=attempts,
                    total_latency_ms=total_ms,
                    first_pass_valid=False,
                    recovered_via_retry=False,
                    error_message=reason,
                )

            validation = self.guardrail.validate(candidate_sql)
            last_validation = validation

            if not validation.is_valid or not validation.safe_sql:
                joined_violations = " | ".join(validation.violations)
                last_error = joined_violations

                # Hard security violations (DDL/DML, multi-statement, file functions) halt immediately
                if validation.security_violation:
                    attempts.append(
                        AttemptTrace(
                            attempt_number=attempt_num,
                            raw_llm_output=raw_output,
                            extracted_sql=candidate_sql,
                            status="security_blocked",
                            llm_latency_ms=llm_ms,
                            validation=validation,
                        )
                    )
                    total_ms = (time.perf_counter() - t0) * 1000.0
                    return CopilotResponse(
                        question=cleaned_question,
                        provider_name=self.provider.provider_name,
                        model_name=self.provider.model_name,
                        succeeded=False,
                        blocked=True,
                        status="blocked",
                        final_sql=None,
                        final_validation=validation,
                        dataframe=None,
                        attempts=attempts,
                        total_latency_ms=total_ms,
                        first_pass_valid=False,
                        recovered_via_retry=False,
                        error_message=joined_violations,
                    )

                feedback: str | None = None
                if attempt_num < max_total_attempts:
                    feedback = (
                        "Your candidate SQL failed the sqlglot AST schema/syntax guardrail:\n"
                        f"{joined_violations}\n\n"
                        "Repair the SQL query using ONLY valid table and column names from semantic_layer.yaml "
                        "(ensure distinct table aliases, valid underscore identifiers without hyphens, and "
                        "explicit expressions for computed columns). Return ONLY the corrected single read-only "
                        "DuckDB SELECT query inside ```sql ... ```."
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append({"role": "user", "content": feedback})

                attempts.append(
                    AttemptTrace(
                        attempt_number=attempt_num,
                        raw_llm_output=raw_output,
                        extracted_sql=candidate_sql,
                        status="ast_violation",
                        llm_latency_ms=llm_ms,
                        validation=validation,
                        error_feedback_sent=feedback,
                    )
                )
                continue

            # AST Guardrail passed -> execute strictly in read-only DuckDB connection
            db_t0 = time.perf_counter()
            try:
                con = duckdb.connect(str(self.duckdb_path), read_only=True)
                try:
                    df = con.execute(validation.safe_sql).fetchdf()
                finally:
                    con.close()
                db_ms = (time.perf_counter() - db_t0) * 1000.0
            except duckdb.Error as exc:
                db_ms = (time.perf_counter() - db_t0) * 1000.0
                err_str = str(exc).strip()
                last_error = f"DuckDB runtime error: {err_str}"
                feedback = None
                if attempt_num < max_total_attempts:
                    feedback = (
                        "Your SQL passed AST validation but failed at runtime in DuckDB (read-only mode):\n"
                        f"{err_str}\n\n"
                        "Fix the DuckDB SQL error and return ONLY the corrected single read-only SELECT query "
                        "inside ```sql ... ```."
                    )
                    messages.append({"role": "assistant", "content": raw_output})
                    messages.append({"role": "user", "content": feedback})

                attempts.append(
                    AttemptTrace(
                        attempt_number=attempt_num,
                        raw_llm_output=raw_output,
                        extracted_sql=candidate_sql,
                        status="runtime_error",
                        llm_latency_ms=llm_ms,
                        duckdb_latency_ms=db_ms,
                        validation=validation,
                        runtime_error=err_str,
                        error_feedback_sent=feedback,
                    )
                )
                continue

            # Execution succeeded!
            attempts.append(
                AttemptTrace(
                    attempt_number=attempt_num,
                    raw_llm_output=raw_output,
                    extracted_sql=candidate_sql,
                    status="success",
                    llm_latency_ms=llm_ms,
                    duckdb_latency_ms=db_ms,
                    validation=validation,
                )
            )
            total_ms = (time.perf_counter() - t0) * 1000.0
            return CopilotResponse(
                question=cleaned_question,
                provider_name=self.provider.provider_name,
                model_name=self.provider.model_name,
                succeeded=True,
                blocked=False,
                status="success",
                final_sql=validation.safe_sql,
                final_validation=validation,
                dataframe=df,
                attempts=attempts,
                total_latency_ms=total_ms,
                first_pass_valid=(attempt_num == 1),
                recovered_via_retry=(attempt_num > 1),
                error_message=None,
            )

        # Exhausted all bounded retries without passing AST + DuckDB execution
        total_ms = (time.perf_counter() - t0) * 1000.0
        all_ast_blocked = all(a.status in {"ast_violation", "security_blocked", "refused"} for a in attempts)
        return CopilotResponse(
            question=cleaned_question,
            provider_name=self.provider.provider_name,
            model_name=self.provider.model_name,
            succeeded=False,
            blocked=all_ast_blocked,
            status="blocked" if all_ast_blocked else "failed_after_retries",
            final_sql=None,
            final_validation=last_validation,
            dataframe=None,
            attempts=attempts,
            total_latency_ms=total_ms,
            first_pass_valid=False,
            recovered_via_retry=False,
            error_message=last_error or "Query failed after bounded self-correction retries.",
        )
