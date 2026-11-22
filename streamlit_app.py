#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Интерактивный Streamlit-дашборд: юнит-экономика Olist, SLA доставки vs CSAT
(с фильтрацией по штатам и категориям) и симулятор порога риска LightGBM.
Запуск: streamlit run streamlit_app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
METRICS_PATH = PROJECT_DIR / "ecommerce_metrics.json"
BI_MART_PATH = PROJECT_DIR / "artifacts" / "orders_bi_mart.parquet"
SCORES_PATH = PROJECT_DIR / "artifacts" / "holdout_scores.parquet"
IMG_PATH = PROJECT_DIR / "ecommerce_dashboard.png"

st.set_page_config(page_title="E-Commerce Unit Economics & CSAT", layout="wide")


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_bi_mart() -> pd.DataFrame:
    return pd.read_parquet(BI_MART_PATH)


@st.cache_data
def load_holdout_scores() -> pd.DataFrame:
    return pd.read_parquet(SCORES_PATH)


def main():
    st.title("E-Commerce: юнит-экономика, SLA доставки и риск низкого CSAT (Olist)")

    if not METRICS_PATH.exists() or not BI_MART_PATH.exists() or not SCORES_PATH.exists():
        st.error("Артефакты не найдены. Сначала запустите: python analyze_ecommerce.py")
        return

    m = load_metrics()
    mart = load_bi_mart()
    scores = load_holdout_scores()
    ue = m["unit_economics"]
    fn = m["funnel"]

    # Sidebar filters
    st.sidebar.header("Фильтры витрины заказов")
    all_states = sorted(mart["customer_state"].dropna().unique().tolist())
    top_cats = mart["category_en"].value_counts().head(25).index.tolist()
    sel_states = st.sidebar.multiselect("Штаты покупателей (пусто = все)", options=all_states, default=[])
    sel_cats = st.sidebar.multiselect("Топ-25 категорий (пусто = все)", options=top_cats, default=[])

    df = mart
    if sel_states:
        df = df[df["customer_state"].isin(sel_states)]
    if sel_cats:
        df = df[df["category_en"].isin(sel_cats)]

    # Top KPI row on filtered slice
    n_orders = len(df)
    gmv = float(df["payment_total"].sum())
    aov = gmv / max(n_orders, 1)
    delay_share = 100.0 * float(df["is_delayed"].mean()) if n_orders else 0.0
    csat_all = 100.0 * float(df["is_satisfied"].mean()) if n_orders else 0.0
    on_time_csat = 100.0 * float(df.loc[df["is_delayed"] == 0, "is_satisfied"].mean()) if (df["is_delayed"] == 0).any() else 0.0
    delayed_csat = 100.0 * float(df.loc[df["is_delayed"] == 1, "is_satisfied"].mean()) if (df["is_delayed"] == 1).any() else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Заказы с отзывами (срез)", f"{n_orders:,}".replace(",", " "), f"CR доставки: {fn['cr_end_to_end_pct']:.2f}%")
    c2.metric("GMV (срез)", f"{gmv:,.0f} BRL".replace(",", " "), f"AOV: {aov:.2f} BRL")
    c3.metric("180-дн. Revenue LTV", f"{ue['cohort_ltv_180d_brl']:.2f} BRL", f"Repeat 180d: {ue['cohort_repeat_180d_pct']:.2f}%")
    c4.metric("Доля просрочек SLA", f"{delay_share:.2f}%", f"CSAT при просрочке: {delayed_csat:.1f}%")
    c5.metric("CSAT (4–5 звезд)", f"{csat_all:.2f}%", f"Падение: {delayed_csat - on_time_csat:.2f} п.п.")

    # Monthly dynamics & SLA buckets on filtered slice
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Динамика GMV и CSAT по месяцам")
        monthly = (
            df[(df["order_month"] >= "2017-01") & (df["order_month"] <= "2018-08")]
            .groupby("order_month", as_index=False)
            .agg(GMV_BRL=("payment_total", "sum"), CSAT_pct=("is_satisfied", lambda s: round(100.0 * s.mean(), 2)))
            .set_index("order_month")
        )
        if not monthly.empty:
            st.bar_chart(monthly[["GMV_BRL"]])
            st.line_chart(monthly[["CSAT_pct"]])

    with col_right:
        st.subheader("CSAT по бакетам просрочки SLA")
        def bucket_fn(d):
            if d <= -7:
                return "1. Раньше >=7 дн"
            if d <= 0:
                return "2. В срок (-6..0 дн)"
            if d <= 3:
                return "3. Опоздание 1–3 дн"
            if d <= 7:
                return "4. Опоздание 4–7 дн"
            if d <= 14:
                return "5. Опоздание 8–14 дн"
            return "6. Опоздание >14 дн"

        if n_orders > 0:
            bdf = (
                df.assign(bucket=df["delivery_delay_days"].map(bucket_fn))
                .groupby("bucket", as_index=False)
                .agg(
                    orders=("is_satisfied", "count"),
                    csat_pct=("is_satisfied", lambda s: round(100.0 * s.mean(), 2)),
                    low_csat_pct=("is_low_csat", lambda s: round(100.0 * s.mean(), 2)),
                    avg_score=("review_score", lambda s: round(float(s.mean()), 2)),
                )
            )
            st.dataframe(bdf, use_container_width=True, hide_index=True)

    # Interactive ML Risk Threshold Simulator on Holdout (N = 25 242)
    st.subheader("Симулятор порога риска низкого CSAT (LightGBM, holdout май–авг 2018, N = 25 242)")
    opt_thr = float(m["low_csat_ml"]["lightgbm"]["optimal_thr"]["threshold"])
    thr = st.slider("Порог вероятности p*", min_value=0.05, max_value=0.85, value=opt_thr, step=0.01)

    y_true = scores["y_true"].to_numpy()
    p_lgb = scores["p_lgb"].to_numpy()
    pred = (p_lgb >= thr).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn_cnt = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn_cnt, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    share = 100.0 * float(pred.mean())

    rule = m["low_csat_ml"]["delay_gt_0_rule"]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Precision", f"{prec * 100:.2f}%", f"Правило delay>0: {rule['precision'] * 100:.2f}%")
    s2.metric("Recall", f"{rec * 100:.2f}%", f"Правило delay>0: {rule['recall'] * 100:.2f}%")
    s3.metric("F1-score", f"{f1:.4f}", f"Правило delay>0: {rule['f1']:.4f}")
    s4.metric("Охват заказов", f"{share:.2f}%", f"{int(pred.sum()):,} из {len(y_true):,}".replace(",", " "))

    if IMG_PATH.exists():
        with st.expander("Сводный статический отчет (ecommerce_dashboard.png)", expanded=False):
            st.image(str(IMG_PATH), use_container_width=True)


if __name__ == "__main__":
    main()
