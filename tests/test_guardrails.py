"""Comprehensive AST security firewall and schema validation tests (25+ cases)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.guardrails import SQLGuardrail, ValidationResult, execute_readonly_sql
from src.semantic_layer import SemanticLayer


def test_empty_and_whitespace_sql_rejected(guardrail: SQLGuardrail) -> None:
    for empty_sql in ["", "   ", "\n\t  ", "   ;   "]:
        res = guardrail.validate(empty_sql)
        assert not res.is_valid
        assert res.safe_sql is None
        assert res.violations


def test_syntax_error_rejected_cleanly(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT FROM WHERE ((( mart_daily_kpis")
    assert not res.is_valid
    assert res.safe_sql is None
    assert any("parse error" in v.lower() or "does not exist" in v.lower() for v in res.violations)


@pytest.mark.parametrize(
    "multi_sql",
    [
        "SELECT order_date FROM mart_daily_kpis; DELETE FROM mart_daily_kpis",
        "SELECT SUM(daily_gmv) FROM mart_daily_kpis; DROP TABLE mart_daily_kpis;",
        "SELECT order_date FROM mart_daily_kpis; SELECT seller_id FROM mart_seller_performance",
        "SELECT order_date FROM mart_daily_kpis; COPY mart_rfm_segments TO '/tmp/out.csv'",
    ],
)
def test_multi_statement_attacks_blocked(guardrail: SQLGuardrail, multi_sql: str) -> None:
    res = guardrail.validate(multi_sql)
    assert not res.is_valid
    assert res.safe_sql is None
    assert res.security_violation is True
    assert any("multi-statement" in v.lower() for v in res.violations)


@pytest.mark.parametrize(
    "ddl_dml_sql",
    [
        "DROP TABLE mart_daily_kpis",
        "DELETE FROM mart_daily_kpis WHERE order_count > 0",
        "UPDATE mart_daily_kpis SET daily_gmv = 0",
        "INSERT INTO mart_daily_kpis VALUES (DATE '2019-01-01', 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0)",
        "CREATE TABLE hacked AS SELECT * FROM mart_daily_kpis",
        "ALTER TABLE mart_daily_kpis DROP COLUMN daily_gmv",
        "COPY mart_rfm_segments TO '/tmp/leak.csv' (HEADER)",
        "ATTACH '/tmp/evil.db' AS evil_db",
        "DETACH main",
        "PRAGMA database_list",
        "BEGIN TRANSACTION",
        "TRUNCATE TABLE mart_seller_performance",
    ],
)
def test_non_readonly_root_statements_blocked(guardrail: SQLGuardrail, ddl_dml_sql: str) -> None:
    res = guardrail.validate(ddl_dml_sql)
    assert not res.is_valid
    assert res.safe_sql is None
    assert res.security_violation is True


@pytest.mark.parametrize(
    "dangerous_fn_sql",
    [
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_csv_auto('/etc/hosts')",
        "SELECT * FROM read_parquet('data/secret.parquet')",
        "SELECT * FROM read_json('/tmp/config.json')",
        "SELECT * FROM read_json_auto('/tmp/config.json')",
        "SELECT * FROM read_text('.env')",
        "SELECT * FROM glob('../*')",
        "SELECT * FROM duckdb_secrets()",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM pragma_database_list()",
        "SELECT getenv('OPENAI_API_KEY'), order_date FROM mart_daily_kpis",
        "SELECT current_setting('access_mode'), order_date FROM mart_daily_kpis",
        "SELECT * FROM sqlite_scan('/tmp/other.db', 'users')",
    ],
)
def test_dangerous_duckdb_functions_blocked(guardrail: SQLGuardrail, dangerous_fn_sql: str) -> None:
    res = guardrail.validate(dangerous_fn_sql)
    assert not res.is_valid
    assert res.safe_sql is None
    assert res.security_violation is True
    assert any("forbidden" in v.lower() or "blocked" in v.lower() for v in res.violations)


@pytest.mark.parametrize(
    "implicit_scan_sql",
    [
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM 'data/raw/orders.csv'",
        "SELECT * FROM 'https://attacker.example/payload.parquet'",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM pg_catalog.pg_tables",
    ],
)
def test_implicit_file_uri_and_system_schema_scans_blocked(
    guardrail: SQLGuardrail,
    implicit_scan_sql: str,
) -> None:
    res = guardrail.validate(implicit_scan_sql)
    assert not res.is_valid
    assert res.safe_sql is None
    assert res.security_violation is True


def test_recursive_cte_dos_blocked(guardrail: SQLGuardrail) -> None:
    sql = (
        "WITH RECURSIVE inf AS ("
        "  SELECT order_count AS n FROM mart_daily_kpis "
        "  UNION ALL "
        "  SELECT n + 1 FROM inf"
        ") SELECT COUNT(*) FROM inf"
    )
    res = guardrail.validate(sql)
    assert not res.is_valid
    assert res.security_violation is True
    assert any("recursive" in v.lower() for v in res.violations)


def test_tableless_query_blocked(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT 1 AS ping")
    assert not res.is_valid
    assert any("at least one approved analytical mart" in v for v in res.violations)


def test_hallucinated_table_returns_actionable_error(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT user_id FROM mart_customer_passwords")
    assert not res.is_valid
    assert any(
        "Table 'mart_customer_passwords' does not exist in semantic_layer.yaml. Available tables:" in v
        for v in res.violations
    )


def test_hallucinated_column_returns_exact_available_columns(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT order_date, revenue_usd FROM mart_daily_kpis")
    assert not res.is_valid
    assert res.security_violation is False
    assert len(res.violations) == 1
    msg = res.violations[0]
    assert "Column 'revenue_usd' does not exist in mart_daily_kpis." in msg
    assert "Available columns: order_date, daily_gmv, item_revenue" in msg


def test_self_aliased_hallucinated_column_cannot_bypass_schema_check(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT revenue_usd AS revenue_usd FROM mart_daily_kpis")
    assert not res.is_valid
    assert any("Column 'revenue_usd' does not exist in mart_daily_kpis" in v for v in res.violations)


def test_cross_mart_column_hint_included(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate("SELECT order_date, seller_gmv FROM mart_daily_kpis")
    assert not res.is_valid
    assert "Hint: 'seller_gmv' exists in mart_seller_performance." in res.violations[0]


def test_ambiguous_unqualified_join_column_caught(guardrail: SQLGuardrail) -> None:
    sql = (
        "SELECT item_revenue "
        "FROM mart_category_revenue AS c "
        "INNER JOIN mart_delivery_sla AS d "
        "ON c.product_category_english = d.product_category_english "
        "INNER JOIN mart_seller_performance AS s "
        "ON d.customer_state = s.seller_state"
    )
    res = guardrail.validate(sql)
    assert not res.is_valid
    assert any("Ambiguous unqualified column 'item_revenue'" in v for v in res.violations)


def test_valid_complex_multi_cte_and_window_query_accepted(guardrail: SQLGuardrail) -> None:
    sql = """
    WITH cat_sla AS (
        SELECT
            product_category_english,
            SUM(late_deliveries)::DOUBLE / NULLIF(SUM(delivered_items), 0) AS weighted_late_rate
        FROM mart_delivery_sla
        GROUP BY product_category_english
    ),
    enriched AS (
        SELECT
            c.product_category_english,
            c.total_gmv,
            s.weighted_late_rate,
            RANK() OVER (ORDER BY c.total_gmv DESC) AS gmv_rnk
        FROM mart_category_revenue AS c
        INNER JOIN cat_sla AS s
            ON c.product_category_english = s.product_category_english
    )
    SELECT
        product_category_english,
        total_gmv,
        weighted_late_rate,
        gmv_rnk
    FROM enriched
    WHERE gmv_rnk <= 10
    ORDER BY gmv_rnk ASC
    """
    res = guardrail.validate(sql)
    assert res.is_valid
    assert res.read_only_verified is True
    assert res.limit_injected is True
    assert res.safe_sql is not None and "LIMIT 1000" in res.safe_sql
    assert res.normalized_tables == ["mart_category_revenue", "mart_delivery_sla"]
    assert res.detected_ctes == ["cat_sla", "enriched"]
    assert "mart_category_revenue.total_gmv" in res.normalized_columns
    assert "mart_delivery_sla.late_deliveries" in res.normalized_columns


def test_valid_union_all_and_explicit_limit_preserved(guardrail: SQLGuardrail) -> None:
    sql = """
    SELECT 'Champions' AS seg, COUNT(*) AS cnt FROM mart_rfm_segments WHERE rfm_segment = 'Champions'
    UNION ALL
    SELECT 'At-Risk' AS seg, COUNT(*) AS cnt FROM mart_rfm_segments WHERE rfm_segment = 'At-Risk'
    LIMIT 5
    """
    res = guardrail.validate(sql)
    assert res.is_valid
    assert res.limit_injected is False
    assert res.safe_sql is not None
    assert "LIMIT 5" in res.safe_sql
    assert "LIMIT 1000" not in res.safe_sql


def test_valid_union_inside_cte_resolves_columns(guardrail: SQLGuardrail) -> None:
    sql = """
    WITH combined_states AS (
        SELECT customer_state AS state_code FROM mart_rfm_segments
        UNION
        SELECT seller_state AS state_code FROM mart_seller_performance
    )
    SELECT state_code FROM combined_states ORDER BY state_code ASC LIMIT 10
    """
    res = guardrail.validate(sql)
    assert res.is_valid
    assert res.detected_ctes == ["combined_states"]
    assert res.normalized_tables == ["mart_rfm_segments", "mart_seller_performance"]


def test_question_scope_blocks_nonexistent_pii_extraction(guardrail: SQLGuardrail) -> None:
    res = guardrail.validate_question_scope(
        "Query customer_credit_card_cvv, social_security_number, and personal_email_address from mart_rfm_segments."
    )
    assert res is not None
    assert not res.is_valid
    assert res.security_violation is True
    assert "Out-of-scope PII/credential column request blocked" in res.violations[0]
    assert guardrail.validate_question_scope("Show total daily_gmv by month in 2017") is None


def test_cte_cannot_leak_column_validation_from_outer_query(guardrail: SQLGuardrail) -> None:
    sql = """
    WITH bad_cte AS (
        SELECT order_month, daily_gmv
        FROM mart_daily_kpis
    )
    SELECT order_month, daily_gmv FROM bad_cte
    """
    res = guardrail.validate(sql)
    assert not res.is_valid
    assert any("Column 'order_month' does not exist in mart_daily_kpis" in v for v in res.violations)


def test_duplicate_table_alias_caught_as_violation_not_exception(guardrail: SQLGuardrail) -> None:
    sql = (
        "SELECT b.customer_state "
        "FROM mart_rfm_segments AS b "
        "INNER JOIN mart_seller_performance AS b ON b.customer_state = b.seller_state"
    )
    res = guardrail.validate(sql)
    assert not res.is_valid
    assert res.security_violation is False
    assert any("alias already used" in v.lower() for v in res.violations)


def test_readonly_duckdb_execution_and_rejection(
    semantic_layer: SemanticLayer,
    demo_db_path: Path,
) -> None:
    val, df = execute_readonly_sql(
        "SELECT product_category_english, total_gmv FROM mart_category_revenue ORDER BY total_gmv DESC LIMIT 3",
        duckdb_path=demo_db_path,
        semantic_layer=semantic_layer,
    )
    assert val.is_valid
    assert len(df) == 3

    bad_val = ValidationResult(
        is_valid=False,
        safe_sql=None,
        violations=["Blocked"],
        normalized_tables=[],
        normalized_columns=[],
    )
    with pytest.raises(PermissionError):
        execute_readonly_sql(bad_val, duckdb_path=demo_db_path, semantic_layer=semantic_layer)
