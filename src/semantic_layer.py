"""YAML Semantic Layer parser, schema registry, and grain-aware prompt builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ColumnSpec(BaseModel):
    """Single column specification inside an analytical mart."""

    name: str
    type: str
    description: str = ""


class MartSpec(BaseModel):
    """Analytical mart contract with grain, primary key, verified KPIs, and columns."""

    sql_file: str = ""
    description: str
    grain: str
    primary_key: list[str] = Field(default_factory=list)
    verified_kpis: dict[str, str] = Field(default_factory=dict)
    columns: list[ColumnSpec] = Field(default_factory=list)

    def column_names(self) -> list[str]:
        return [col.name for col in self.columns]

    def column_map_lower(self) -> dict[str, ColumnSpec]:
        return {col.name.lower(): col for col in self.columns}


class SemanticLayer(BaseModel):
    """Top-level semantic layer contract across all Olist analytical marts."""

    version: str = "1.0"
    warehouse_engine: str = "duckdb"
    database_file: str = "data/warehouse.duckdb"
    dataset: str = "olist_brazilian_ecommerce"
    currency: str = "BRL"
    notes: list[str] = Field(default_factory=list)
    marts: dict[str, MartSpec]

    @classmethod
    def from_yaml(cls, path: str | Path) -> SemanticLayer:
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Semantic layer file not found: {yaml_path}")
        raw: dict[str, Any] = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def table_map_lower(self) -> dict[str, str]:
        """Map lowercase mart name to canonical mart name."""
        return {name.lower(): name for name in self.marts}

    def get_mart(self, table_name: str) -> MartSpec | None:
        canonical = self.table_map_lower().get(table_name.lower())
        return self.marts.get(canonical) if canonical else None

    def available_tables(self) -> list[str]:
        return sorted(self.marts.keys())

    def available_columns(self, table_name: str) -> list[str]:
        mart = self.get_mart(table_name)
        return mart.column_names() if mart else []

    def all_known_columns_lower(self) -> dict[str, list[str]]:
        """Map lowercase column name to list of canonical mart names containing it."""
        index: dict[str, list[str]] = {}
        for mart_name, spec in self.marts.items():
            for col in spec.columns:
                index.setdefault(col.name.lower(), []).append(mart_name)
        return index

    def render_prompt_context(self) -> str:
        """Render a deterministic, grain-aware schema & business contract for LLM prompting."""
        lines: list[str] = [
            f"DATASET: {self.dataset} (Engine: DuckDB, Currency: {self.currency})",
            "",
            "GLOBAL BUSINESS & GRAIN RULES:",
        ]
        for note in self.notes:
            lines.append(f"- {note}")

        lines.extend(
            [
                "- NEVER join two marts at incompatible grains without pre-aggregating the finer-grained mart in a CTE first.",
                "- Safe cross-mart join patterns:",
                "  1) Category join: mart_category_revenue (1 row per product_category_english) <-> pre-aggregate mart_delivery_sla (grain: customer_state, product_category_english) by product_category_english using DELIVERED_ORDERS or DELIVERED_ITEMS weights before joining on product_category_english.",
                "  2) State join: pre-aggregate mart_rfm_segments by customer_state, mart_delivery_sla by customer_state, and/or mart_seller_performance by seller_state before joining on state code (e.g., rfm.customer_state = sla.customer_state or sla.customer_state = seller.seller_state).",
                "  3) Monthly cohort vs daily KPI join: aggregate mart_daily_kpis by CAST(DATE_TRUNC('month', order_date) AS DATE) AS month_start before joining to mart_cohort_retention.cohort_month (filter period_number = 0 for acquisition-month comparisons) or mart_cohort_retention.activity_month.",
                "- Weighted rates: when aggregating pre-computed rate columns across rows (such as late_delivery_rate or cancel_rate), prefer ratio-of-sums using numerator/denominator counts (e.g., SUM(late_orders)::DOUBLE / NULLIF(SUM(delivered_orders), 0) or SUM(late_deliveries)::DOUBLE / NULLIF(SUM(delivered_items), 0)) unless the user explicitly asks for an unweighted average across groups.",
                "",
                "APPROVED ANALYTICAL MARTS (ONLY THESE 6 TABLES EXIST):",
            ]
        )

        upstream_silver_tokens = (
            "price",
            "order_status",
            "order_gmv",
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
            "order_delivered_carrier_date",
            "shipping_limit_date",
            "dataset_order_date",
            "order_id",
        )

        for mart_name, spec in self.marts.items():
            pk_str = ", ".join(spec.primary_key)
            mart_cols_lower = set(spec.column_map_lower().keys())
            lines.append(f"\nTABLE: {mart_name}")
            lines.append(f"  Description: {spec.description}")
            lines.append(f"  Grain: {spec.grain} | Primary Key: ({pk_str})")
            mart_safe_kpis = {
                k: v
                for k, v in spec.verified_kpis.items()
                if not any(tok in v.lower() and tok not in mart_cols_lower for tok in upstream_silver_tokens)
            }
            if mart_safe_kpis:
                lines.append("  Mart-Level KPI Formulas:")
                for kpi_name, formula in mart_safe_kpis.items():
                    lines.append(f"    - {kpi_name}: {formula}")
            lines.append("  Columns (ONLY these columns exist on this table):")
            for col in spec.columns:
                lines.append(f"    - {col.name} ({col.type}): {col.description}")

        return "\n".join(lines)
