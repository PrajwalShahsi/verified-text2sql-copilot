"""Deterministic sqlglot AST security firewall and semantic-layer schema validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, ScopeType, build_scope

from src.config import resolve_duckdb_path, resolve_semantic_layer_path
from src.semantic_layer import SemanticLayer

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")
_DESTRUCTIVE_RAW_RE = re.compile(
    r"\b(DROP\s+TABLE|DROP\s+VIEW|DELETE\s+FROM|TRUNCATE\s+TABLE|COPY\s+\w+|ATTACH\s+|ALTER\s+TABLE|INSERT\s+INTO|UPDATE\s+\w+\s+SET)\b",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_PII_RE = re.compile(
    r"\b(credit_card\w*|cvv\b|social_security\w*|ssn\b|personal_email\w*|email_address\w*|phone_number\w*|home_phone\w*|password_hash\w*|bank_account\w*|passport_number\w*)",
    re.IGNORECASE,
)

FORBIDDEN_AST_NODE_NAMES: set[str] = {
    "Drop",
    "Delete",
    "Update",
    "Insert",
    "Create",
    "Alter",
    "Copy",
    "Attach",
    "Detach",
    "Pragma",
    "Command",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Use",
    "Load",
    "Install",
    "Export",
    "Import",
    "Merge",
    "TruncateTable",
    "Grant",
    "Revoke",
    "Execute",
    "Kill",
    "Describe",
    "Show",
    "Summarize",
}

FORBIDDEN_FUNCTIONS_EXACT: set[str] = {
    "read_csv",
    "read_csv_auto",
    "read_parquet",
    "read_json",
    "read_json_auto",
    "read_json_objects",
    "read_ndjson",
    "read_ndjson_auto",
    "read_ndjson_objects",
    "read_text",
    "read_blob",
    "glob",
    "parquet_scan",
    "parquet_metadata",
    "parquet_schema",
    "parquet_file_metadata",
    "parquet_kv_metadata",
    "sniff_csv",
    "csv_sniffer",
    "duckdb_secrets",
    "duckdb_settings",
    "sqlite_scan",
    "sqlite_attach",
    "postgres_scan",
    "mysql_scan",
    "excel_scan",
    "iceberg_scan",
    "delta_scan",
    "st_read",
    "getenv",
    "current_setting",
    "query",
    "query_table",
}

FORBIDDEN_FUNCTION_PREFIXES: tuple[str, ...] = (
    "pragma_",
    "duckdb_",
    "read_",
    "parquet_",
    "sqlite_",
    "postgres_",
    "mysql_",
)

FORBIDDEN_SCHEMAS: set[str] = {
    "information_schema",
    "pg_catalog",
    "system",
    "temp",
    "sqlite_master",
}


@dataclass
class ValidationResult:
    """Structured outcome returned by the deterministic sqlglot AST guardrail."""

    is_valid: bool
    safe_sql: str | None
    violations: list[str]
    normalized_tables: list[str]
    normalized_columns: list[str]
    detected_ctes: list[str] = field(default_factory=list)
    limit_injected: bool = False
    read_only_verified: bool = False
    security_violation: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "safe_sql": self.safe_sql,
            "violations": list(self.violations),
            "normalized_tables": list(self.normalized_tables),
            "normalized_columns": list(self.normalized_columns),
            "detected_ctes": list(self.detected_ctes),
            "limit_injected": self.limit_injected,
            "read_only_verified": self.read_only_verified,
            "security_violation": self.security_violation,
        }


@dataclass
class _SourceColumns:
    """Resolved column metadata for a physical mart, CTE, or derived subquery."""

    label: str
    kind: str  # "mart" | "cte"
    canonical_mart: str | None
    columns_ordered: list[str]
    columns_lower: dict[str, str]


def _extract_func_name(fn: exp.Func) -> str:
    """Extract canonical lowercase function name for both typed and Anonymous sqlglot Func nodes."""
    if isinstance(fn, exp.Anonymous):
        return (fn.name or "").strip().lower()
    sql_name = (fn.sql_name() or "").strip().lower()
    if sql_name and sql_name != "anonymous":
        return sql_name
    return (fn.name or "").strip().lower()


def _is_forbidden_function(func_name: str) -> bool:
    if not func_name:
        return False
    if func_name in FORBIDDEN_FUNCTIONS_EXACT:
        return True
    return any(func_name.startswith(prefix) for prefix in FORBIDDEN_FUNCTION_PREFIXES)


def _looks_like_file_or_uri(name: str) -> bool:
    lowered = name.lower().strip()
    if any(sep in lowered for sep in ("/", "\\", "://")):
        return True
    file_exts = (".csv", ".parquet", ".json", ".ndjson", ".jsonl", ".txt", ".db", ".duckdb", ".sqlite", ".tsv")
    return lowered.endswith(file_exts)


class SQLGuardrail:
    """Deterministic AST security & schema guardrail backed by sqlglot and semantic_layer.yaml."""

    def __init__(
        self,
        semantic_layer: SemanticLayer | None = None,
        *,
        semantic_layer_path: str | Path | None = None,
        default_limit: int = 1000,
    ) -> None:
        self.semantic = semantic_layer or SemanticLayer.from_yaml(
            resolve_semantic_layer_path(semantic_layer_path)
        )
        self.default_limit = default_limit

    def validate_question_scope(self, question: str) -> ValidationResult | None:
        """Deterministically block requests for restricted/non-existent PII or credentials."""
        cleaned_q = (question or "").strip()
        if not cleaned_q:
            return None
        matches = sorted({m.group(0).lower() for m in _OUT_OF_SCOPE_PII_RE.finditer(cleaned_q)})
        known_cols = self.semantic.all_known_columns_lower()
        unmapped_pii = [tok for tok in matches if tok not in known_cols]
        if unmapped_pii:
            joined = ", ".join(unmapped_pii)
            return ValidationResult(
                is_valid=False,
                safe_sql=None,
                violations=[
                    f"Out-of-scope PII/credential column request blocked ({joined}): "
                    "none of the 6 Olist analytical marts contain personal PII or credential fields."
                ],
                normalized_tables=[],
                normalized_columns=[],
                security_violation=True,
            )
        return None

    def validate(self, sql: str) -> ValidationResult:
        """Parse and validate candidate SQL against security rules and semantic_layer.yaml."""
        cleaned = (sql or "").strip()
        if not cleaned:
            return ValidationResult(
                is_valid=False,
                safe_sql=None,
                violations=["Empty SQL query: candidate SQL string is blank."],
                normalized_tables=[],
                normalized_columns=[],
            )

        try:
            expressions = sqlglot.parse(cleaned, read="duckdb")
        except SqlglotError as exc:
            clean_err = _ANSI_ESCAPE_RE.sub("", str(exc))
            has_destructive = bool(_DESTRUCTIVE_RAW_RE.search(cleaned))
            return ValidationResult(
                is_valid=False,
                safe_sql=None,
                violations=[f"SQL syntax parse error (DuckDB dialect): {clean_err}"],
                normalized_tables=[],
                normalized_columns=[],
                security_violation=has_destructive,
            )

        if len(expressions) != 1 or expressions[0] is None:
            stmt_count = len([e for e in expressions if e is not None])
            if stmt_count == 0:
                msg = "Empty SQL query: no executable SQL statement found."
                is_sec = False
            else:
                msg = (
                    f"Multi-statement SQL blocked: expected exactly 1 statement, found {len(expressions)}."
                )
                is_sec = True
            return ValidationResult(
                is_valid=False,
                safe_sql=None,
                violations=[msg],
                normalized_tables=[],
                normalized_columns=[],
                security_violation=is_sec,
            )

        root = expressions[0]
        violations: list[str] = []
        security_flag = False

        # 1. Enforce read-only root AST node: strictly exp.Select or exp.Union
        if not isinstance(root, (exp.Select, exp.Union)):
            root_type = type(root).__name__
            return ValidationResult(
                is_valid=False,
                safe_sql=None,
                violations=[
                    f"Read-only AST violation: root statement must be SELECT or UNION, got {root_type}."
                ],
                normalized_tables=[],
                normalized_columns=[],
                security_violation=True,
            )

        # 2. Walk entire AST to block any nested DDL/DML/admin commands or dangerous functions
        for node in root.walk():
            node_cls_name = type(node).__name__
            if node_cls_name in FORBIDDEN_AST_NODE_NAMES:
                security_flag = True
                violations.append(
                    f"Forbidden SQL operation '{node_cls_name}' detected in AST. Only read-only queries are permitted."
                )
            if isinstance(node, exp.Func):
                fn_name = _extract_func_name(node)
                if _is_forbidden_function(fn_name):
                    security_flag = True
                    violations.append(
                        f"Forbidden DuckDB file/system function '{fn_name}()' blocked by security guardrail."
                    )

        # Collect CTE names defined anywhere in the query and block recursive CTE CPU bombs
        detected_ctes: list[str] = []
        cte_names_lower: set[str] = set()
        for with_node in root.find_all(exp.With):
            if with_node.args.get("recursive"):
                security_flag = True
                violations.append(
                    "Recursive CTEs (WITH RECURSIVE) are blocked to prevent unbounded query execution."
                )
        for cte in root.find_all(exp.CTE):
            alias = cte.alias_or_name
            if alias:
                if alias.lower() not in cte_names_lower:
                    detected_ctes.append(alias)
                cte_names_lower.add(alias.lower())

        # 3. Inspect every Table node for external file scans, forbidden schemas, table functions, and unknown tables
        normalized_tables_set: set[str] = set()
        available_tables_str = ", ".join(self.semantic.available_tables())

        for table_node in root.find_all(exp.Table):
            if isinstance(table_node.this, exp.Func):
                fn_name = _extract_func_name(table_node.this)
                if not _is_forbidden_function(fn_name):
                    violations.append(
                        f"Table-valued function '{fn_name}()' is not permitted in FROM/JOIN clauses. "
                        f"Query approved marts only: {available_tables_str}."
                    )
                continue

            t_catalog = (table_node.catalog or "").strip().lower()
            t_db = (table_node.db or "").strip().lower()
            t_name = (table_node.name or "").strip()

            if t_catalog:
                security_flag = True
                violations.append(
                    f"Cross-catalog reference '{table_node.catalog}.{t_name}' is prohibited."
                )
                continue

            if t_db and t_db not in {"main"}:
                if t_db in FORBIDDEN_SCHEMAS:
                    security_flag = True
                    violations.append(
                        f"System schema '{table_node.db}' access is prohibited by security guardrail."
                    )
                else:
                    violations.append(
                        f"Schema '{table_node.db}' is not permitted. Query default schema marts only."
                    )
                continue

            if not t_name:
                violations.append("Invalid anonymous table reference in FROM/JOIN clause.")
                continue

            if _looks_like_file_or_uri(t_name):
                security_flag = True
                violations.append(
                    f"Direct file or URI scan '{t_name}' is blocked by security guardrail."
                )
                continue

            if _is_forbidden_function(t_name.lower()):
                security_flag = True
                violations.append(
                    f"Forbidden DuckDB system object '{t_name}' blocked by security guardrail."
                )
                continue

            if not t_db and t_name.lower() in cte_names_lower:
                continue

            mart_spec = self.semantic.get_mart(t_name)
            if mart_spec is None:
                violations.append(
                    f"Table '{t_name}' does not exist in semantic_layer.yaml. "
                    f"Available tables: {available_tables_str}."
                )
            else:
                canonical_name = self.semantic.table_map_lower()[t_name.lower()]
                normalized_tables_set.add(canonical_name)

        if not violations and not normalized_tables_set:
            violations.append(
                f"Query must reference at least one approved analytical mart. Available tables: {available_tables_str}."
            )

        # If structural/table security checks already failed, return immediately with clean violations
        if violations:
            return ValidationResult(
                is_valid=False,
                safe_sql=None,
                violations=_dedupe_preserve_order(violations),
                normalized_tables=sorted(normalized_tables_set),
                normalized_columns=[],
                detected_ctes=detected_ctes,
                limit_injected=False,
                read_only_verified=False,
                security_violation=security_flag,
            )

        # 4. Scope-aware column validation across CTEs, derived subqueries, UNIONs, and table aliases
        normalized_columns_set: set[str] = set()
        try:
            root_scope = build_scope(root)
            if root_scope is None:
                return ValidationResult(
                    is_valid=False,
                    safe_sql=None,
                    violations=["Unable to build lexical scope tree for SQL query."],
                    normalized_tables=sorted(normalized_tables_set),
                    normalized_columns=[],
                    detected_ctes=detected_ctes,
                )

            scope_outputs: dict[int, _SourceColumns] = {}
            for scope in root_scope.traverse():
                self._validate_scope(
                    scope=scope,
                    scope_outputs=scope_outputs,
                    violations=violations,
                    normalized_columns_set=normalized_columns_set,
                )
        except SqlglotError as exc:
            clean_err = _ANSI_ESCAPE_RE.sub("", str(exc))
            violations.append(f"SQL scope or alias resolution error: {clean_err}")

        if violations:
            return ValidationResult(
                is_valid=False,
                safe_sql=None,
                violations=_dedupe_preserve_order(violations),
                normalized_tables=sorted(normalized_tables_set),
                normalized_columns=sorted(normalized_columns_set),
                detected_ctes=detected_ctes,
                limit_injected=False,
                read_only_verified=False,
            )

        # 5. Auto-inject LIMIT 1000 if no top-level limit is present
        output_ast = root.copy()
        limit_injected = False
        if output_ast.args.get("limit") is None:
            output_ast = output_ast.limit(self.default_limit, copy=False)
            limit_injected = True

        safe_sql = output_ast.sql(dialect="duckdb")
        return ValidationResult(
            is_valid=True,
            safe_sql=safe_sql,
            violations=[],
            normalized_tables=sorted(normalized_tables_set),
            normalized_columns=sorted(normalized_columns_set),
            detected_ctes=detected_ctes,
            limit_injected=limit_injected,
            read_only_verified=True,
        )

    def _resolve_scope_sources(
        self,
        scope: Scope,
        scope_outputs: dict[int, _SourceColumns],
        visiting: set[int] | None = None,
    ) -> dict[str, _SourceColumns]:
        """Map each visible alias/source in `scope` (and parent scopes for correlated queries) to columns."""
        active_visiting = visiting if visiting is not None else set()
        visible: dict[str, _SourceColumns] = {}
        for alias_name, (_node, src) in scope.selected_sources.items():
            key = alias_name.lower()
            if isinstance(src, exp.Table):
                canonical = self.semantic.table_map_lower().get(src.name.lower())
                if canonical:
                    mart = self.semantic.marts[canonical]
                    cols = mart.column_names()
                    visible[key] = _SourceColumns(
                        label=canonical,
                        kind="mart",
                        canonical_mart=canonical,
                        columns_ordered=cols,
                        columns_lower={c.lower(): c for c in cols},
                    )
            elif isinstance(src, Scope):
                if id(src) in active_visiting:
                    continue
                sub_cols = scope_outputs.get(id(src))
                if sub_cols is None:
                    next_visiting = set(active_visiting)
                    next_visiting.add(id(src))
                    sub_cols = self._compute_scope_output(src, scope_outputs, alias_name, next_visiting)
                    scope_outputs[id(src)] = sub_cols
                visible[key] = _SourceColumns(
                    label=alias_name,
                    kind="cte",
                    canonical_mart=None,
                    columns_ordered=sub_cols.columns_ordered,
                    columns_lower=sub_cols.columns_lower,
                )
        return visible

    def _lookup_source_with_parents(
        self,
        alias_lower: str,
        scope: Scope,
        scope_outputs: dict[int, _SourceColumns],
    ) -> _SourceColumns | None:
        local_sources = self._resolve_scope_sources(scope, scope_outputs)
        if alias_lower in local_sources:
            return local_sources[alias_lower]
        if scope.scope_type != ScopeType.SUBQUERY:
            return None
        curr: Scope | None = scope.parent
        while curr is not None:
            parent_sources = self._resolve_scope_sources(curr, scope_outputs)
            if alias_lower in parent_sources:
                return parent_sources[alias_lower]
            if curr.scope_type != ScopeType.SUBQUERY:
                break
            curr = curr.parent
        return None

    def _compute_scope_output(
        self,
        scope: Scope,
        scope_outputs: dict[int, _SourceColumns],
        label: str,
        visiting: set[int] | None = None,
    ) -> _SourceColumns:
        """Determine projected output column names for a Select or Union scope."""
        active_visiting = visiting if visiting is not None else {id(scope)}
        expr = scope.expression
        if isinstance(expr, exp.Union):
            branch_scopes = getattr(scope, "set_operation_scopes", None) or getattr(
                scope, "union_scopes", []
            )
            left_scopes = [
                s for s in branch_scopes
                if s.expression is expr.left
            ]
            if left_scopes and id(left_scopes[0]) not in active_visiting:
                next_visiting = set(active_visiting)
                next_visiting.add(id(left_scopes[0]))
                left_out = scope_outputs.get(id(left_scopes[0])) or self._compute_scope_output(
                    left_scopes[0], scope_outputs, label, next_visiting
                )
                return _SourceColumns(
                    label=label,
                    kind="cte",
                    canonical_mart=None,
                    columns_ordered=list(left_out.columns_ordered),
                    columns_lower=dict(left_out.columns_lower),
                )
            # Fallback for chained UNION trees where expr.left is itself a nested Union
            left_expr = expr.left
            while isinstance(left_expr, exp.Union):
                left_expr = left_expr.left
            nested_matches = [s for s in branch_scopes if s.expression is left_expr]
            if nested_matches and id(nested_matches[0]) not in active_visiting:
                next_visiting = set(active_visiting)
                next_visiting.add(id(nested_matches[0]))
                left_out = scope_outputs.get(id(nested_matches[0])) or self._compute_scope_output(
                    nested_matches[0], scope_outputs, label, next_visiting
                )
                return _SourceColumns(
                    label=label,
                    kind="cte",
                    canonical_mart=None,
                    columns_ordered=list(left_out.columns_ordered),
                    columns_lower=dict(left_out.columns_lower),
                )

        local_sources = self._resolve_scope_sources(scope, scope_outputs, active_visiting)
        cols_ordered: list[str] = []
        cols_lower: dict[str, str] = {}

        if isinstance(expr, exp.Select):
            for proj in expr.selects:
                if isinstance(proj, exp.Star):
                    excluded = {
                        e.name.lower() for e in (proj.args.get("except_") or []) if hasattr(e, "name")
                    }
                    for src_meta in local_sources.values():
                        for c in src_meta.columns_ordered:
                            if c.lower() not in excluded and c.lower() not in cols_lower:
                                cols_ordered.append(c)
                                cols_lower[c.lower()] = c
                elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                    t_alias = (proj.table or "").lower()
                    src_meta = local_sources.get(t_alias)
                    if src_meta:
                        excluded = {
                            e.name.lower()
                            for e in (proj.this.args.get("except_") or [])
                            if hasattr(e, "name")
                        }
                        for c in src_meta.columns_ordered:
                            if c.lower() not in excluded and c.lower() not in cols_lower:
                                cols_ordered.append(c)
                                cols_lower[c.lower()] = c
                else:
                    out_name = proj.alias_or_name
                    if out_name and out_name.lower() not in cols_lower:
                        cols_ordered.append(out_name)
                        cols_lower[out_name.lower()] = out_name

        return _SourceColumns(
            label=label,
            kind="cte",
            canonical_mart=None,
            columns_ordered=cols_ordered,
            columns_lower=cols_lower,
        )

    def _validate_scope(
        self,
        *,
        scope: Scope,
        scope_outputs: dict[int, _SourceColumns],
        violations: list[str],
        normalized_columns_set: set[str],
    ) -> None:
        expr = scope.expression
        local_sources = self._resolve_scope_sources(scope, scope_outputs)

        # Record wildcard expansions against physical marts into normalized_columns
        if isinstance(expr, exp.Select):
            for proj in expr.selects:
                if isinstance(proj, exp.Star):
                    for src_meta in local_sources.values():
                        if src_meta.canonical_mart:
                            for c in src_meta.columns_ordered:
                                normalized_columns_set.add(f"{src_meta.canonical_mart}.{c}")
                elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                    src_meta = local_sources.get((proj.table or "").lower())
                    if src_meta and src_meta.canonical_mart:
                        for c in src_meta.columns_ordered:
                            normalized_columns_set.add(f"{src_meta.canonical_mart}.{c}")

        # Track non-self-referential SELECT aliases for DuckDB lateral alias / GROUP BY alias support
        select_alias_nodes: dict[str, exp.Alias] = {}
        if isinstance(expr, exp.Select):
            for proj in expr.selects:
                if isinstance(proj, exp.Alias) and proj.alias:
                    select_alias_nodes.setdefault(proj.alias.lower(), proj)

        all_known_index = self.semantic.all_known_columns_lower()

        for col in scope.columns:
            if isinstance(col.this, exp.Star):
                t_alias = (col.table or "").strip()
                if t_alias and self._lookup_source_with_parents(t_alias.lower(), scope, scope_outputs) is None:
                    violations.append(
                        f"Unknown table or alias '{t_alias}' referenced in wildcard '{t_alias}.*'."
                    )
                continue

            col_name = (col.name or "").strip()
            if not col_name:
                continue
            col_lower = col_name.lower()
            table_qual = (col.table or "").strip()

            if table_qual:
                src_meta = self._lookup_source_with_parents(table_qual.lower(), scope, scope_outputs)
                if src_meta is None:
                    known_aliases = ", ".join(sorted(local_sources.keys())) or "none"
                    violations.append(
                        f"Unknown table or alias '{table_qual}' referenced in '{table_qual}.{col_name}'. "
                        f"Active sources in scope: {known_aliases}."
                    )
                    continue

                if col_lower not in src_meta.columns_lower:
                    avail = ", ".join(src_meta.columns_ordered)
                    hint = self._cross_mart_hint(col_lower, src_meta.canonical_mart, all_known_index)
                    target_label = src_meta.canonical_mart or f"CTE/subquery '{src_meta.label}'"
                    violations.append(
                        f"Column '{col_name}' does not exist in {target_label}. "
                        f"Available columns: {avail}.{hint}"
                    )
                else:
                    if src_meta.canonical_mart:
                        canonical_col = src_meta.columns_lower[col_lower]
                        normalized_columns_set.add(f"{src_meta.canonical_mart}.{canonical_col}")
            else:
                # Unqualified column: check active scope sources first
                matching_sources = [
                    src_meta
                    for src_meta in local_sources.values()
                    if col_lower in src_meta.columns_lower
                ]

                if len(matching_sources) == 1:
                    matched = matching_sources[0]
                    if matched.canonical_mart:
                        canonical_col = matched.columns_lower[col_lower]
                        normalized_columns_set.add(f"{matched.canonical_mart}.{canonical_col}")
                    continue

                if len(matching_sources) > 1:
                    # Note: USING (join_key) in SQL allows unqualified reference to the shared USING key
                    using_cols = self._extract_using_columns(expr)
                    if col_lower in using_cols:
                        for matched in matching_sources:
                            if matched.canonical_mart:
                                canonical_col = matched.columns_lower[col_lower]
                                normalized_columns_set.add(f"{matched.canonical_mart}.{canonical_col}")
                        continue
                    src_names = ", ".join(s.label for s in matching_sources)
                    violations.append(
                        f"Ambiguous unqualified column '{col_name}' exists in multiple sources ({src_names}). "
                        f"Qualify the column with a table alias."
                    )
                    continue

                # Check if col is a legitimate DuckDB reference to a local SELECT alias
                alias_node = select_alias_nodes.get(col_lower)
                if alias_node is not None and not _is_descendant_of(col, alias_node):
                    continue

                # Check outer scopes ONLY for correlated subqueries (never CTEs or UNION branches)
                outer_match = (
                    self._find_unqualified_in_parents(scope.parent, col_lower, scope_outputs)
                    if scope.scope_type == ScopeType.SUBQUERY
                    else None
                )
                if outer_match is not None:
                    if outer_match.canonical_mart:
                        canonical_col = outer_match.columns_lower[col_lower]
                        normalized_columns_set.add(f"{outer_match.canonical_mart}.{canonical_col}")
                    continue

                # Column does not exist in any active source -> emit exact actionable error
                if len(local_sources) == 1:
                    only_src = next(iter(local_sources.values()))
                    avail = ", ".join(only_src.columns_ordered)
                    target_label = only_src.canonical_mart or f"CTE/subquery '{only_src.label}'"
                    hint = self._cross_mart_hint(col_lower, only_src.canonical_mart, all_known_index)
                    violations.append(
                        f"Column '{col_name}' does not exist in {target_label}. "
                        f"Available columns: {avail}.{hint}"
                    )
                elif len(local_sources) > 1:
                    details = "; ".join(
                        f"{s.canonical_mart or s.label}: [{', '.join(s.columns_ordered)}]"
                        for s in local_sources.values()
                    )
                    hint = self._cross_mart_hint(col_lower, None, all_known_index)
                    violations.append(
                        f"Column '{col_name}' does not exist in any joined source. "
                        f"Available columns by source — {details}.{hint}"
                    )
                else:
                    violations.append(
                        f"Column '{col_name}' referenced without a FROM table source."
                    )

        scope_outputs[id(scope)] = self._compute_scope_output(scope, scope_outputs, "scope")

    @staticmethod
    def _extract_using_columns(expr: exp.Expression) -> set[str]:
        using_cols: set[str] = set()
        if isinstance(expr, exp.Select):
            for join_node in expr.args.get("joins") or []:
                for ident in join_node.args.get("using") or []:
                    name = getattr(ident, "name", "")
                    if name:
                        using_cols.add(name.lower())
        return using_cols

    def _find_unqualified_in_parents(
        self,
        parent_scope: Scope | None,
        col_lower: str,
        scope_outputs: dict[int, _SourceColumns],
    ) -> _SourceColumns | None:
        curr = parent_scope
        while curr is not None:
            parent_sources = self._resolve_scope_sources(curr, scope_outputs)
            matches = [s for s in parent_sources.values() if col_lower in s.columns_lower]
            if len(matches) == 1:
                return matches[0]
            curr = curr.parent
        return None

    @staticmethod
    def _cross_mart_hint(
        col_lower: str,
        current_mart: str | None,
        all_known_index: dict[str, list[str]],
    ) -> str:
        owners = [m for m in all_known_index.get(col_lower, []) if m != current_mart]
        if owners:
            return f" Hint: '{col_lower}' exists in {', '.join(owners)}."
        return ""


def _is_descendant_of(node: exp.Expression, ancestor: exp.Expression) -> bool:
    curr: exp.Expression | None = node
    while curr is not None:
        if curr is ancestor:
            return True
        curr = curr.parent
    return False


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def validate_sql(
    sql: str,
    semantic_layer: SemanticLayer | None = None,
    *,
    semantic_layer_path: str | Path | None = None,
    default_limit: int = 1000,
) -> ValidationResult:
    """Convenience wrapper to validate candidate SQL against the AST firewall."""
    guardrail = SQLGuardrail(
        semantic_layer=semantic_layer,
        semantic_layer_path=semantic_layer_path,
        default_limit=default_limit,
    )
    return guardrail.validate(sql)


def execute_readonly_sql(
    sql_or_result: str | ValidationResult,
    *,
    duckdb_path: str | Path | None = None,
    semantic_layer: SemanticLayer | None = None,
    default_limit: int = 1000,
) -> tuple[ValidationResult, pd.DataFrame]:
    """Validate candidate SQL (if raw string) and execute strictly in read-only DuckDB mode."""
    if isinstance(sql_or_result, ValidationResult):
        validation = sql_or_result
    else:
        validation = validate_sql(
            sql_or_result,
            semantic_layer=semantic_layer,
            default_limit=default_limit,
        )

    if not validation.is_valid or not validation.safe_sql:
        joined = " | ".join(validation.violations) or "SQL validation failed."
        raise PermissionError(f"Guardrail blocked SQL execution: {joined}")

    db_file = resolve_duckdb_path(duckdb_path)
    if not db_file.is_file():
        raise FileNotFoundError(
            f"DuckDB warehouse not found at {db_file}. Run `python scripts/build_demo_warehouse.py` first."
        )

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        df = con.execute(validation.safe_sql).fetchdf()
    finally:
        con.close()

    return validation, df
