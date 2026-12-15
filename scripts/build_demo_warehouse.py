"""Build a deterministic standalone Olist analytical demo warehouse (~5,000 rows).

Supports two workflows:
1. Standalone reproducibility: generates `data/demo_warehouse.duckdb` with 5,000 realistic
   synthetic rows across all 6 Olist analytical marts matching `semantic_layer.yaml`.
2. External warehouse verification: if `DUCKDB_PATH` points to an existing Project 2
   `warehouse.duckdb`, validates that all 6 marts and required columns exist.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import resolve_semantic_layer_path
from src.semantic_layer import SemanticLayer

BRAZIL_STATES: list[tuple[str, float, float]] = [
    # (state_code, demand_weight, base_transit_days)
    ("SP", 0.42, 5.4),
    ("RJ", 0.13, 10.8),
    ("MG", 0.11, 9.2),
    ("RS", 0.055, 13.1),
    ("PR", 0.050, 9.8),
    ("SC", 0.038, 11.4),
    ("BA", 0.034, 16.5),
    ("DF", 0.022, 11.2),
    ("ES", 0.020, 12.0),
    ("GO", 0.020, 12.8),
    ("PE", 0.017, 18.2),
    ("CE", 0.014, 19.6),
    ("PA", 0.010, 22.4),
    ("MT", 0.009, 16.9),
    ("MA", 0.008, 20.5),
    ("MS", 0.007, 13.9),
    ("PB", 0.006, 19.1),
    ("PI", 0.005, 20.2),
    ("RN", 0.005, 18.9),
    ("AL", 0.004, 19.8),
    ("SE", 0.0035, 18.4),
    ("TO", 0.003, 17.6),
    ("RO", 0.0025, 21.8),
    ("AM", 0.002, 25.4),
    ("AC", 0.001, 24.7),
    ("AP", 0.0008, 26.1),
    ("RR", 0.0007, 27.3),
]

STATE_CITIES: dict[str, list[str]] = {
    "SP": ["sao paulo", "campinas", "guarulhos", "ribeirao preto", "santos", "sorocaba", "ibitinga"],
    "RJ": ["rio de janeiro", "niteroi", "petropolis", "duque de caxias"],
    "MG": ["belo horizonte", "uberlandia", "juiz de fora", "contagem"],
    "RS": ["porto alegre", "caxias do sul", "canoas", "pelotas"],
    "PR": ["curitiba", "londrina", "maringa", "cascavel"],
    "SC": ["florianopolis", "joinville", "blumenau", "itajai"],
    "BA": ["salvador", "feira de santana", "vitoria da conquista"],
    "DF": ["brasilia"],
    "ES": ["vitoria", "vila velha", "serra"],
    "GO": ["goiania", "anapolis"],
    "PE": ["recife", "jaboatao dos guararapes"],
    "CE": ["fortaleza", "caucaia"],
}

OLIST_CATEGORIES: list[str] = [
    "health_beauty",
    "watches_gifts",
    "bed_bath_table",
    "sports_leisure",
    "computers_accessories",
    "furniture_decor",
    "housewares",
    "cool_stuff",
    "auto",
    "garden_tools",
    "toys",
    "baby",
    "perfumery",
    "telephony",
    "office_furniture",
    "stationery",
    "computers",
    "pet_shop",
    "musical_instruments",
    "small_appliances",
    "electronics",
    "consoles_games",
    "fashion_bags_accessories",
    "luggage_accessories",
    "construction_tools_construction",
    "home_appliances_2",
    "home_construction",
    "home_appliances",
    "agro_industry_and_commerce",
    "furniture_living_room",
    "market_place",
    "fixed_telephony",
    "home_confort",
    "air_conditioning",
    "audio",
    "small_appliances_home_oven_and_coffee",
    "books_general_interest",
    "kitchen_dining_laundry_garden_furniture",
    "construction_tools_lights",
    "industry_commerce_and_business",
    "food",
    "art",
    "drinks",
    "fashion_shoes",
    "construction_tools_safety",
    "signaling_and_security",
    "christmas_supplies",
    "fashion_male_clothing",
    "costruction_tools_garden",
    "books_technical",
    "furniture_bedroom",
    "tablets_printing_image",
    "construction_tools_tools",
    "food_drink",
    "fashion_underwear_beach",
    "cine_photo",
    "furniture_mattress_and_upholstery",
    "dvds_blu_ray",
    "music",
    "books_imported",
    "party_supplies",
    "fashion_female_clothing",
    "fashio_female_clothing",
    "La_Cuisine",
    "arts_and_craftmanship",
    "diapers_and_hygiene",
    "flowers",
    "home_comfort_2",
    "fashion_sport",
    "cds_dvds_musicals",
    "fashion_childrens_clothes",
    "pc_gamer",
    "security_and_services",
    "uncategorized",
]


def _generate_daily_kpis(rng: random.Random) -> pd.DataFrame:
    """Generate 730 rows of continuous daily KPIs (2016-09-04 to 2018-09-03)."""
    start_dt = date(2016, 9, 4)
    num_days = 730
    weekday_mult = [1.14, 1.12, 1.09, 1.05, 0.98, 0.79, 0.83]  # Mon..Sun

    raw_rows: list[dict[str, Any]] = []
    for idx in range(num_days):
        curr = start_dt + timedelta(days=idx)
        # Smooth marketplace ramp from late 2016 through 2018 + Black Friday spike
        progress = idx / num_days
        base_orders = 18.0 + 215.0 * (1.0 / (1.0 + math.exp(-7.5 * (progress - 0.34))))
        if curr == date(2017, 11, 24):
            bf_mult = 4.6
        elif date(2017, 11, 23) <= curr <= date(2017, 11, 28):
            bf_mult = 1.95
        elif date(2018, 5, 21) <= curr <= date(2018, 5, 31):
            # May 2018 truckers strike dip
            bf_mult = 0.62
        else:
            bf_mult = 1.0

        noise = rng.uniform(0.86, 1.15)
        order_count = max(1, int(round(base_orders * weekday_mult[curr.weekday()] * bf_mult * noise)))
        active_buyers = max(1, int(round(order_count * rng.uniform(0.96, 0.995))))
        aov = round(rng.uniform(142.0, 178.0), 2)
        daily_gmv = round(order_count * aov, 2)
        freight_share = rng.uniform(0.125, 0.162)
        freight_value = round(daily_gmv * freight_share, 2)
        item_revenue = round(daily_gmv - freight_value, 2)

        delivered_orders = max(1, int(round(order_count * rng.uniform(0.955, 0.99))))
        strike_sla_bump = 0.16 if date(2018, 5, 10) <= curr <= date(2018, 6, 5) else 0.0
        late_rate_target = min(0.45, max(0.01, rng.uniform(0.035, 0.098) + strike_sla_bump))
        late_orders = int(round(delivered_orders * late_rate_target))
        late_delivery_rate = round(late_orders / delivered_orders, 6) if delivered_orders else 0.0

        raw_rows.append(
            {
                "order_date": curr,
                "daily_gmv": daily_gmv,
                "item_revenue": item_revenue,
                "freight_value": freight_value,
                "order_count": order_count,
                "active_buyers": active_buyers,
                "aov": round(daily_gmv / order_count, 2),
                "delivered_orders": delivered_orders,
                "late_orders": late_orders,
                "late_delivery_rate": late_delivery_rate,
            }
        )

    df = pd.DataFrame(raw_rows)
    df["gmv_7d_avg"] = df["daily_gmv"].rolling(7, min_periods=1).mean().round(2)
    df["gmv_28d_avg"] = df["daily_gmv"].rolling(28, min_periods=1).mean().round(2)
    df["orders_7d_avg"] = df["order_count"].rolling(7, min_periods=1).mean().round(2)

    lag7 = df["daily_gmv"].shift(7)
    lag28 = df["daily_gmv"].shift(28)
    df["gmv_wow_delta"] = (df["daily_gmv"] - lag7).round(2)
    df["gmv_wow_pct"] = ((df["daily_gmv"] - lag7) / lag7).round(6)
    df["gmv_mom_delta"] = (df["daily_gmv"] - lag28).round(2)
    df["gmv_mom_pct"] = ((df["daily_gmv"] - lag28) / lag28).round(6)

    ordered_cols = [
        "order_date",
        "daily_gmv",
        "item_revenue",
        "freight_value",
        "order_count",
        "active_buyers",
        "aov",
        "gmv_7d_avg",
        "gmv_28d_avg",
        "orders_7d_avg",
        "gmv_wow_delta",
        "gmv_wow_pct",
        "gmv_mom_delta",
        "gmv_mom_pct",
        "delivered_orders",
        "late_orders",
        "late_delivery_rate",
    ]
    return df[ordered_cols]


def _add_months(d: date, months: int) -> date:
    year = d.year + (d.month - 1 + months) // 12
    month = (d.month - 1 + months) % 12 + 1
    return date(year, month, 1)


def _generate_cohort_retention(rng: random.Random) -> pd.DataFrame:
    """Generate 195 rows across 20 monthly customer cohorts (2017-01 to 2018-08)."""
    cohort_starts = [_add_months(date(2017, 1, 1), m) for m in range(20)]
    max_month = date(2018, 8, 1)
    rows: list[dict[str, Any]] = []

    for idx, c_month in enumerate(cohort_starts):
        cohort_size = int(round(1250 + idx * 240 + (1800 if c_month == date(2017, 11, 1) else 0) + rng.uniform(-120, 120)))
        cum_gmv = 0.0
        for period in range(13):
            act_month = _add_months(c_month, period)
            if act_month > max_month:
                break
            if period == 0:
                active_customers = cohort_size
                period_orders = int(round(cohort_size * rng.uniform(1.005, 1.03)))
            else:
                # Realistic Olist low-single-digit monthly repeat retention decay
                base_ret = rng.uniform(0.0038, 0.0085) * (1.0 / (1.0 + 0.16 * (period - 1)))
                active_customers = max(2, int(round(cohort_size * base_ret)))
                period_orders = max(active_customers, int(round(active_customers * rng.uniform(1.0, 1.12))))

            retention_rate = round(active_customers / cohort_size, 6)
            period_gmv = round(period_orders * rng.uniform(148.0, 174.0), 2)
            cum_gmv = round(cum_gmv + period_gmv, 2)
            cum_ltv = round(cum_gmv / cohort_size, 2)

            rows.append(
                {
                    "cohort_month": c_month,
                    "period_number": period,
                    "activity_month": act_month,
                    "cohort_size": cohort_size,
                    "active_customers": active_customers,
                    "period_orders": period_orders,
                    "retention_rate": retention_rate,
                    "period_gmv": period_gmv,
                    "cumulative_cohort_gmv": cum_gmv,
                    "cumulative_ltv": cum_ltv,
                }
            )

    return pd.DataFrame(rows)


def _assign_rfm_segment(r: int, f: int, m: int) -> str:
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 4:
        return "Loyal"
    if r >= 4 and f >= 2:
        return "Potential Loyalist"
    if r == 3 and f >= 2:
        return "Need Attention"
    if r <= 2 and (f >= 3 or m >= 4):
        return "At-Risk"
    return "Hibernating"


def _generate_rfm_segments(rng: random.Random, num_customers: int = 2400) -> pd.DataFrame:
    """Generate 2,400 unique customer RFM rows spanning all Brazilian states & segments."""
    states = [s[0] for s in BRAZIL_STATES]
    weights = [s[1] for s in BRAZIL_STATES]
    snapshot_date = date(2018, 9, 4)

    raw: list[dict[str, Any]] = []
    for idx in range(num_customers):
        cust_id = f"cust_{idx + 1:06d}_{rng.randrange(1000, 9999)}"
        state = rng.choices(states, weights=weights, k=1)[0]
        recency_days = int(round(rng.triangular(1, 690, 195)))
        last_order = snapshot_date - timedelta(days=recency_days)

        # Ensure realistic multi-order tail (~12% repeat in synthetic sample for rich segment queries)
        roll = rng.random()
        if roll < 0.84:
            freq = 1
        elif roll < 0.94:
            freq = 2
        elif roll < 0.985:
            freq = 3
        else:
            freq = rng.randint(4, 9)

        span_days = 0 if freq == 1 else rng.randint(7, min(360, max(10, (last_order - date(2016, 10, 1)).days)))
        first_order = last_order - timedelta(days=span_days)
        aov = round(rng.lognormvariate(math.log(135.0), 0.58), 2)
        aov = min(3200.0, max(24.0, aov))
        monetary = round(freq * aov, 2)

        raw.append(
            {
                "customer_unique_id": cust_id,
                "customer_state": state,
                "first_order_date": first_order,
                "last_order_date": last_order,
                "recency_days": recency_days,
                "frequency_orders": freq,
                "monetary_gmv": monetary,
                "avg_order_value": round(monetary / freq, 2),
            }
        )

    df = pd.DataFrame(raw)
    # Compute quintile 1..5 scores deterministically
    df = df.sort_values(["recency_days", "monetary_gmv", "customer_unique_id"], ascending=[False, True, True]).reset_index(drop=True)
    df["r_score"] = (df.index * 5 // len(df)) + 1

    df = df.sort_values(["frequency_orders", "monetary_gmv", "recency_days", "customer_unique_id"], ascending=[True, True, False, True]).reset_index(drop=True)
    df["f_score"] = (df.index * 5 // len(df)) + 1

    df = df.sort_values(["monetary_gmv", "frequency_orders", "customer_unique_id"], ascending=[True, True, True]).reset_index(drop=True)
    df["m_score"] = (df.index * 5 // len(df)) + 1

    df["rfm_code"] = 100 * df["r_score"] + 10 * df["f_score"] + df["m_score"]
    df["rfm_total_score"] = df["r_score"] + df["f_score"] + df["m_score"]
    df["rfm_segment"] = [
        _assign_rfm_segment(int(r), int(f), int(m))
        for r, f, m in zip(df["r_score"], df["f_score"], df["m_score"])
    ]

    ordered_cols = [
        "customer_unique_id",
        "customer_state",
        "first_order_date",
        "last_order_date",
        "recency_days",
        "frequency_orders",
        "monetary_gmv",
        "avg_order_value",
        "r_score",
        "f_score",
        "m_score",
        "rfm_code",
        "rfm_total_score",
        "rfm_segment",
    ]
    return df[ordered_cols].sort_values("customer_unique_id").reset_index(drop=True)


def _generate_category_revenue(rng: random.Random) -> pd.DataFrame:
    """Generate 74 product category commercial summary rows matching Olist hierarchy."""
    rows: list[dict[str, Any]] = []
    for rank_idx, category in enumerate(OLIST_CATEGORIES):
        # Pareto distribution over categories anchored on health_beauty (~R$ 1.43M)
        scale = 1.0 / ((rank_idx + 1) ** 0.86)
        fulfilled_orders = max(8, int(round(9200 * scale * rng.uniform(0.92, 1.08))))
        cancel_rate = round(rng.uniform(0.003, 0.024), 6)
        canceled_orders = max(0, int(round(fulfilled_orders * cancel_rate / (1.0 - cancel_rate))))
        total_orders = fulfilled_orders + canceled_orders
        actual_cancel_rate = round(canceled_orders / total_orders, 6) if total_orders else 0.0

        units_sold = int(round(fulfilled_orders * rng.uniform(1.04, 1.24)))
        avg_unit_price = rng.uniform(75.0, 210.0) if rank_idx < 15 else rng.uniform(45.0, 185.0)
        item_revenue = round(units_sold * avg_unit_price * 0.82, 2)
        freight_ratio = rng.uniform(0.11, 0.27)
        freight_total = round(item_revenue * freight_ratio, 2)
        total_gmv = round(item_revenue + freight_total, 2)

        rows.append(
            {
                "product_category_english": category,
                "total_orders": total_orders,
                "fulfilled_orders": fulfilled_orders,
                "canceled_orders": canceled_orders,
                "units_sold": units_sold,
                "item_revenue": item_revenue,
                "freight_total": freight_total,
                "total_gmv": total_gmv,
                "freight_to_revenue_ratio": round(freight_total / item_revenue, 6),
                "net_item_margin_ratio": round(item_revenue / total_gmv, 6),
                "cancel_rate": actual_cancel_rate,
                "avg_review_score": round(rng.uniform(3.72, 4.42), 4),
            }
        )

    df = pd.DataFrame(rows).sort_values("total_gmv", ascending=False).reset_index(drop=True)
    grand_gmv = float(df["total_gmv"].sum())
    df["revenue_share_pct"] = (df["total_gmv"] / grand_gmv).round(6)
    df["revenue_rank"] = df.index + 1

    ordered_cols = [
        "product_category_english",
        "total_orders",
        "fulfilled_orders",
        "canceled_orders",
        "units_sold",
        "item_revenue",
        "freight_total",
        "total_gmv",
        "freight_to_revenue_ratio",
        "net_item_margin_ratio",
        "cancel_rate",
        "avg_review_score",
        "revenue_share_pct",
        "revenue_rank",
    ]
    return df[ordered_cols]


def _generate_delivery_sla(rng: random.Random, target_rows: int = 800) -> pd.DataFrame:
    """Generate 800 (customer_state, product_category_english) logistics SLA cells."""
    candidate_pairs: list[tuple[str, float, float, str, int]] = []
    for state_code, s_weight, transit_base in BRAZIL_STATES:
        # Higher-volume states cover more categories
        max_cats = 55 if s_weight >= 0.10 else (36 if s_weight >= 0.02 else 22)
        for cat_idx, cat_name in enumerate(OLIST_CATEGORIES[:max_cats]):
            candidate_pairs.append((state_code, s_weight, transit_base, cat_name, cat_idx))

    rng.shuffle(candidate_pairs)
    selected = candidate_pairs[:target_rows]

    rows: list[dict[str, Any]] = []
    for state_code, s_weight, transit_base, cat_name, cat_idx in selected:
        cat_scale = 1.0 / ((cat_idx + 1) ** 0.72)
        delivered_orders = max(3, int(round(2400 * s_weight * cat_scale * rng.uniform(0.75, 1.30))))
        delivered_items = max(delivered_orders, int(round(delivered_orders * rng.uniform(1.03, 1.20))))

        approval_hours = round(rng.uniform(6.5, 16.5), 3)
        handoff_days = round(rng.uniform(1.8, 4.4), 3)
        carrier_days = round(max(1.6, transit_base * rng.uniform(0.82, 1.22)), 3)
        actual_days = round(approval_hours / 24.0 + handoff_days + carrier_days, 3)
        estimated_days = round(actual_days + rng.uniform(5.5, 14.5), 3)
        delta_days = round(actual_days - estimated_days, 3)

        # Longer-transit Northern/Northeastern states exhibit higher SLA breach rates
        base_late = min(0.38, max(0.015, 0.025 + (transit_base - 5.0) * 0.0075 + rng.uniform(-0.02, 0.045)))
        late_deliveries = int(round(delivered_items * base_late))
        late_rate = round(late_deliveries / delivered_items, 6)

        rows.append(
            {
                "customer_state": state_code,
                "product_category_english": cat_name,
                "delivered_orders": delivered_orders,
                "delivered_items": delivered_items,
                "avg_actual_delivery_days": actual_days,
                "avg_estimated_delivery_days": estimated_days,
                "avg_delivery_delta_days": delta_days,
                "avg_approval_delay_hours": approval_hours,
                "avg_seller_handoff_days": handoff_days,
                "avg_carrier_transit_days": carrier_days,
                "late_deliveries": late_deliveries,
                "late_delivery_rate": late_rate,
            }
        )

    df = pd.DataFrame(rows)
    df["state_category_late_rank"] = (
        df.groupby("customer_state")["late_delivery_rate"]
        .rank(method="min", ascending=False)
        .astype("int64")
    )
    ordered_cols = [
        "customer_state",
        "product_category_english",
        "delivered_orders",
        "delivered_items",
        "avg_actual_delivery_days",
        "avg_estimated_delivery_days",
        "avg_delivery_delta_days",
        "avg_approval_delay_hours",
        "avg_seller_handoff_days",
        "avg_carrier_transit_days",
        "late_deliveries",
        "late_delivery_rate",
        "state_category_late_rank",
    ]
    return df[ordered_cols].sort_values(["customer_state", "state_category_late_rank"]).reset_index(drop=True)


def _generate_seller_performance(rng: random.Random, num_sellers: int = 801) -> pd.DataFrame:
    """Generate 801 seller performance rows with exact ranks and percentiles."""
    seller_states = ["SP", "PR", "MG", "SC", "RJ", "RS", "GO", "DF", "BA", "ES", "PE", "CE"]
    seller_weights = [0.58, 0.11, 0.09, 0.06, 0.055, 0.045, 0.015, 0.012, 0.01, 0.008, 0.008, 0.007]

    rows: list[dict[str, Any]] = []
    for idx in range(num_sellers):
        seller_id = f"seller_{idx + 1:04d}_{rng.randrange(1000, 9999)}"
        state = rng.choices(seller_states, weights=seller_weights, k=1)[0]
        city_pool = STATE_CITIES.get(state, [f"{state.lower()} capital"])
        city = rng.choice(city_pool)

        distinct_orders = max(1, int(round(rng.lognormvariate(math.log(22.0), 1.05))))
        distinct_orders = min(1450, distinct_orders)
        units_sold = max(distinct_orders, int(round(distinct_orders * rng.uniform(1.02, 1.28))))
        avg_item_price = round(min(980.0, max(19.0, rng.lognormvariate(math.log(105.0), 0.62))), 2)
        item_revenue = round(units_sold * avg_item_price, 2)
        freight_value = round(item_revenue * rng.uniform(0.11, 0.24), 2)
        seller_gmv = round(item_revenue + freight_value, 2)

        late_ship = round(min(0.65, max(0.0, rng.betavariate(1.4, 11.0))), 6)
        late_deliv = round(min(0.55, max(0.0, late_ship * 0.45 + rng.betavariate(1.2, 18.0))), 6)
        review_score = round(min(5.0, max(1.5, 4.38 - 1.15 * late_deliv - 0.55 * late_ship + rng.uniform(-0.35, 0.32))), 4)

        rows.append(
            {
                "seller_id": seller_id,
                "seller_city": city,
                "seller_state": state,
                "distinct_orders": distinct_orders,
                "units_sold": units_sold,
                "item_revenue": item_revenue,
                "freight_value": freight_value,
                "seller_gmv": seller_gmv,
                "avg_item_price": avg_item_price,
                "late_shipment_rate": late_ship,
                "late_delivery_rate": late_deliv,
                "avg_review_score": review_score,
            }
        )

    df = pd.DataFrame(rows)
    n = len(df)
    df = df.sort_values("seller_gmv", ascending=True).reset_index(drop=True)
    df["gmv_percentile"] = (df.index / max(1, n - 1)).round(6)

    df = df.sort_values(["avg_review_score", "seller_gmv"], ascending=[True, True]).reset_index(drop=True)
    df["review_score_percentile"] = (df.index / max(1, n - 1)).round(6)

    df = df.sort_values("seller_gmv", ascending=False).reset_index(drop=True)
    df["gmv_rank"] = df.index + 1

    ordered_cols = [
        "seller_id",
        "seller_city",
        "seller_state",
        "distinct_orders",
        "units_sold",
        "item_revenue",
        "freight_value",
        "seller_gmv",
        "avg_item_price",
        "late_shipment_rate",
        "late_delivery_rate",
        "avg_review_score",
        "gmv_percentile",
        "review_score_percentile",
        "gmv_rank",
    ]
    return df[ordered_cols]


def _materialize_mart(
    con: duckdb.DuckDBPyConnection,
    mart_name: str,
    df: pd.DataFrame,
    semantic: SemanticLayer,
) -> int:
    """Create typed DuckDB mart table matching semantic_layer.yaml column types exactly."""
    spec = semantic.get_mart(mart_name)
    if spec is None:
        raise ValueError(f"Mart {mart_name!r} missing from semantic_layer.yaml")

    con.register("_staging_df", df)
    cast_exprs = [f"CAST({col.name} AS {col.type}) AS {col.name}" for col in spec.columns]
    select_clause = ", ".join(cast_exprs)
    con.execute(f"CREATE OR REPLACE TABLE {mart_name} AS SELECT {select_clause} FROM _staging_df")
    con.unregister("_staging_df")
    row_count = con.execute(f"SELECT COUNT(*) FROM {mart_name}").fetchall()[0][0]
    return int(row_count)


def build_demo_warehouse(
    output_path: str | Path | None = None,
    semantic_layer_path: str | Path | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Generate deterministic standalone `data/demo_warehouse.duckdb` (~5,000 rows)."""
    target_db = Path(output_path) if output_path else (PROJECT_ROOT / "data" / "demo_warehouse.duckdb")
    target_db.parent.mkdir(parents=True, exist_ok=True)
    if target_db.exists():
        target_db.unlink()

    semantic = SemanticLayer.from_yaml(resolve_semantic_layer_path(semantic_layer_path))
    rng = random.Random(seed)

    datasets: dict[str, pd.DataFrame] = {
        "mart_daily_kpis": _generate_daily_kpis(rng),
        "mart_cohort_retention": _generate_cohort_retention(rng),
        "mart_rfm_segments": _generate_rfm_segments(rng, num_customers=2400),
        "mart_delivery_sla": _generate_delivery_sla(rng, target_rows=800),
        "mart_category_revenue": _generate_category_revenue(rng),
        "mart_seller_performance": _generate_seller_performance(rng, num_sellers=801),
    }

    counts: dict[str, int] = {}
    con = duckdb.connect(str(target_db), read_only=False)
    try:
        for mart_name, df in datasets.items():
            counts[mart_name] = _materialize_mart(con, mart_name, df, semantic)
    finally:
        con.close()

    return counts


def verify_warehouse(
    db_path: str | Path,
    semantic_layer_path: str | Path | None = None,
) -> dict[str, int]:
    """Verify an existing DuckDB warehouse in read-only mode against semantic_layer.yaml."""
    semantic = SemanticLayer.from_yaml(resolve_semantic_layer_path(semantic_layer_path))
    con = duckdb.connect(str(db_path), read_only=True)
    counts: dict[str, int] = {}
    try:
        existing_tables = {
            row[0].lower(): row[0]
            for row in con.execute("SHOW TABLES").fetchall()
        }
        for mart_name, spec in semantic.marts.items():
            if mart_name.lower() not in existing_tables:
                raise RuntimeError(f"Missing mart table {mart_name!r} in {db_path}")
            cols_info = con.execute(f"DESCRIBE {mart_name}").fetchall()
            actual_cols = {row[0].lower() for row in cols_info}
            missing_cols = [c.name for c in spec.columns if c.name.lower() not in actual_cols]
            if missing_cols:
                raise RuntimeError(f"Mart {mart_name!r} missing columns: {missing_cols}")
            counts[mart_name] = int(con.execute(f"SELECT COUNT(*) FROM {mart_name}").fetchall()[0][0])
    finally:
        con.close()
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standalone Olist demo DuckDB warehouse or verify DUCKDB_PATH.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "demo_warehouse.duckdb",
        help="Output path for standalone synthetic demo warehouse.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify the warehouse pointed to by DUCKDB_PATH without rebuilding demo_warehouse.duckdb.",
    )
    args = parser.parse_args()

    env_duckdb = os.getenv("DUCKDB_PATH", "").strip()
    if env_duckdb and Path(env_duckdb).is_file():
        ext_counts = verify_warehouse(env_duckdb)
        print(f"[DUCKDB_PATH] Verified external warehouse at {env_duckdb} ({sum(ext_counts.values()):,} total rows):")
        for table, cnt in ext_counts.items():
            print(f"  - {table}: {cnt:,} rows")
        if args.verify_only:
            return

    demo_counts = build_demo_warehouse(output_path=args.output, seed=args.seed)
    total_demo = sum(demo_counts.values())
    print(f"[STANDALONE] Built deterministic demo warehouse at {args.output} ({total_demo:,} total rows):")
    for table, cnt in demo_counts.items():
        print(f"  - {table}: {cnt:,} rows")


if __name__ == "__main__":
    main()
