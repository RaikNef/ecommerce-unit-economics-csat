#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Юнит-экономика, SLA доставки, CSAT и скоринг риска негативных отзывов в e-commerce.
Данные: Olist Brazilian E-Commerce (99 441 реальный заказ, 8 реляционных таблиц, 2016-09 — 2018-10).
"""

import json
import sys
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent


def resolve_olist_dir() -> Path:
    candidates = [
        PROJECT_DIR / "data" / "olist-ecommerce",
        PROJECT_DIR.parents[2] / "data" / "olist-ecommerce",
        Path(r"d:\Work\resume\data\olist-ecommerce"),
    ]
    for p in candidates:
        if (p / "olist_orders_dataset.csv").exists():
            return p.resolve()
    raise FileNotFoundError("Could not find olist-ecommerce CSV directory.")


def build_orders_mart(olist_dir: Path) -> pd.DataFrame:
    con = duckdb.connect()
    d = str(olist_dir).replace("\\", "/")
    con.execute(f"CREATE VIEW olist_orders AS SELECT * FROM read_csv_auto('{d}/olist_orders_dataset.csv')")
    con.execute(f"CREATE VIEW olist_customers AS SELECT * FROM read_csv_auto('{d}/olist_customers_dataset.csv')")
    con.execute(f"CREATE VIEW olist_order_items AS SELECT * FROM read_csv_auto('{d}/olist_order_items_dataset.csv')")
    con.execute(f"CREATE VIEW olist_order_payments AS SELECT * FROM read_csv_auto('{d}/olist_order_payments_dataset.csv')")
    con.execute(f"CREATE VIEW olist_order_reviews AS SELECT * FROM read_csv_auto('{d}/olist_order_reviews_dataset.csv')")
    con.execute(f"CREATE VIEW olist_products AS SELECT * FROM read_csv_auto('{d}/olist_products_dataset.csv')")
    con.execute(f"CREATE VIEW olist_sellers AS SELECT * FROM read_csv_auto('{d}/olist_sellers_dataset.csv')")
    con.execute(
        f"CREATE VIEW product_category_translation AS SELECT * FROM read_csv_auto('{d}/product_category_name_translation.csv')"
    )

    sql_path = PROJECT_DIR / "sql" / "unit_economics_csat.sql"
    mart = con.execute(sql_path.read_text(encoding="utf-8")).fetchdf()
    con.close()
    return mart


def two_prop_ztest(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z = (p1 - p2) / max(se, 1e-12)
    pval = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), pval


def compute_product_analytics(mart: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    total_orders = int(len(mart))
    approved_orders = int(mart["approved_ts"].notna().sum())
    shipped_orders = int(mart["carrier_ts"].notna().sum())
    delivered_orders = int((mart["order_status"] == "delivered").sum())

    funnel = {
        "created": total_orders,
        "approved": approved_orders,
        "shipped": shipped_orders,
        "delivered": delivered_orders,
        "cr_created_to_approved_pct": round(100.0 * approved_orders / total_orders, 2),
        "cr_approved_to_shipped_pct": round(100.0 * shipped_orders / approved_orders, 2),
        "cr_shipped_to_delivered_pct": round(100.0 * delivered_orders / shipped_orders, 2),
        "cr_end_to_end_pct": round(100.0 * delivered_orders / total_orders, 2),
    }

    deliv = mart[mart["order_status"] == "delivered"].copy()
    deliv["order_month"] = deliv["purchase_ts"].dt.to_period("M").astype(str)

    # Unit economics on delivered orders
    unique_customers = int(deliv["customer_unique_id"].nunique())
    gmv_total = float(deliv["payment_total"].sum())
    items_gmv_total = float(deliv["items_gmv"].sum())
    freight_total = float(deliv["freight_total"].sum())
    aov = gmv_total / len(deliv)
    arpu = gmv_total / unique_customers
    orders_per_customer = deliv.groupby("customer_unique_id")["order_id"].nunique()
    repeat_buyers = int((orders_per_customer >= 2).sum())
    repeat_rate_pct = 100.0 * repeat_buyers / unique_customers

    # Cohort LTV (customers with >= 180 days observation horizon: first order <= 2018-02-28)
    first_purchase = deliv.groupby("customer_unique_id")["purchase_ts"].min().rename("first_ts")
    deliv = deliv.merge(first_purchase, on="customer_unique_id", how="left")
    deliv["days_since_first"] = (deliv["purchase_ts"] - deliv["first_ts"]).dt.days
    deliv["cohort_month"] = deliv["first_ts"].dt.to_period("M").astype(str)

    mature_custs = first_purchase[first_purchase <= pd.Timestamp("2018-02-28")].index
    mature_orders = deliv[deliv["customer_unique_id"].isin(mature_custs)]
    ltv_30 = float(mature_orders[mature_orders["days_since_first"] <= 30].groupby("customer_unique_id")["payment_total"].sum().mean())
    ltv_180 = float(mature_orders[mature_orders["days_since_first"] <= 180].groupby("customer_unique_id")["payment_total"].sum().mean())
    repeat_180_pct = float(
        100.0
        * (
            mature_orders[mature_orders["days_since_first"] <= 180]
            .groupby("customer_unique_id")["order_id"]
            .nunique()
            >= 2
        ).mean()
    )

    unit_econ = {
        "delivered_orders": int(len(deliv)),
        "unique_customers": unique_customers,
        "gmv_brl": round(gmv_total, 2),
        "items_gmv_brl": round(items_gmv_total, 2),
        "freight_brl": round(freight_total, 2),
        "freight_share_of_gmv_pct": round(100.0 * freight_total / gmv_total, 2),
        "aov_brl": round(aov, 2),
        "arpu_brl": round(arpu, 2),
        "orders_per_customer": round(float(len(deliv) / unique_customers), 4),
        "repeat_buyers": repeat_buyers,
        "repeat_purchase_rate_pct": round(repeat_rate_pct, 2),
        "mature_cohort_customers": int(len(mature_custs)),
        "cohort_ltv_30d_brl": round(ltv_30, 2),
        "cohort_ltv_180d_brl": round(ltv_180, 2),
        "cohort_repeat_180d_pct": round(repeat_180_pct, 2),
    }

    # CSAT & Delivery SLA analysis
    rev = deliv[deliv["review_score"].notna() & deliv["delivery_delay_days"].notna()].copy()
    rev["is_satisfied"] = (rev["review_score"] >= 4).astype(int)
    rev["is_low_csat"] = (rev["review_score"] <= 2).astype(int)
    rev["is_delayed"] = (rev["delivery_delay_days"] > 0).astype(int)

    on_time = rev[rev["is_delayed"] == 0]
    delayed = rev[rev["is_delayed"] == 1]

    z_stat, p_val = two_prop_ztest(
        int(on_time["is_satisfied"].sum()),
        len(on_time),
        int(delayed["is_satisfied"].sum()),
        len(delayed),
    )
    _, mw_p = stats.mannwhitneyu(on_time["review_score"], delayed["review_score"], alternative="two-sided")

    # Delay buckets for dashboard
    def delay_bucket(d):
        if d <= -7:
            return "Раньше ≥7 дн"
        if d <= 0:
            return "В срок (-6..0 дн)"
        if d <= 3:
            return "Опоздание 1–3 дн"
        if d <= 7:
            return "Опоздание 4–7 дн"
        if d <= 14:
            return "Опоздание 8–14 дн"
        return "Опоздание >14 дн"

    bucket_order = [
        "Раньше ≥7 дн",
        "В срок (-6..0 дн)",
        "Опоздание 1–3 дн",
        "Опоздание 4–7 дн",
        "Опоздание 8–14 дн",
        "Опоздание >14 дн",
    ]
    rev["delay_bucket"] = rev["delivery_delay_days"].map(delay_bucket)
    bucket_df = (
        rev.groupby("delay_bucket")
        .agg(
            orders=("order_id", "count"),
            csat_pct=("is_satisfied", lambda s: 100.0 * s.mean()),
            low_csat_pct=("is_low_csat", lambda s: 100.0 * s.mean()),
            avg_score=("review_score", "mean"),
        )
        .reindex(bucket_order)
        .reset_index()
    )

    csat_stats = {
        "reviewed_delivered_orders": int(len(rev)),
        "overall_csat_4_5_pct": round(100.0 * float(rev["is_satisfied"].mean()), 2),
        "overall_low_csat_1_2_pct": round(100.0 * float(rev["is_low_csat"].mean()), 2),
        "overall_avg_score": round(float(rev["review_score"].mean()), 3),
        "delayed_orders_cnt": int(len(delayed)),
        "delayed_orders_share_pct": round(100.0 * len(delayed) / len(rev), 2),
        "on_time_csat_pct": round(100.0 * float(on_time["is_satisfied"].mean()), 2),
        "delayed_csat_pct": round(100.0 * float(delayed["is_satisfied"].mean()), 2),
        "csat_drop_on_delay_pp": round(
            100.0 * float(on_time["is_satisfied"].mean() - delayed["is_satisfied"].mean()), 2
        ),
        "on_time_low_csat_pct": round(100.0 * float(on_time["is_low_csat"].mean()), 2),
        "delayed_low_csat_pct": round(100.0 * float(delayed["is_low_csat"].mean()), 2),
        "delayed_share_of_all_low_csat_pct": round(
            100.0 * float(delayed["is_low_csat"].sum()) / max(float(rev["is_low_csat"].sum()), 1.0), 2
        ),
        "on_time_avg_score": round(float(on_time["review_score"].mean()), 3),
        "delayed_avg_score": round(float(delayed["review_score"].mean()), 3),
        "z_stat_csat": round(z_stat, 2),
        "p_value_csat": float(p_val),
        "mann_whitney_p": float(mw_p),
        "delay_buckets": bucket_df.round(2).to_dict(orient="records"),
    }

    # Monthly trend (full active months 2017-01 .. 2018-08)
    monthly = (
        deliv[(deliv["order_month"] >= "2017-01") & (deliv["order_month"] <= "2018-08")]
        .groupby("order_month")
        .agg(
            orders=("order_id", "count"),
            gmv=("payment_total", "sum"),
            aov=("payment_total", "mean"),
            csat_pct=("review_score", lambda s: 100.0 * (s.dropna() >= 4).mean()),
            delay_share_pct=("delivery_delay_days", lambda s: 100.0 * (s.dropna() > 0).mean()),
        )
        .reset_index()
    )

    return {"funnel": funnel, "unit_economics": unit_econ, "csat_sla": csat_stats}, rev, monthly


def train_low_csat_risk_model(rev: pd.DataFrame) -> tuple[dict, dict]:
    """
    Predict Low CSAT (review_score <= 2) from operational order & delivery features
    with strict temporal split (Train: <= 2018-04-30, Holdout Test: >= 2018-05-01).
    """
    df = rev.sort_values(["purchase_ts", "order_id"]).copy()
    df["estimated_lead_days"] = (df["estimated_ts"] - df["purchase_ts"]).dt.days.astype(float)
    df["approval_hours"] = (df["approved_ts"] - df["purchase_ts"]).dt.total_seconds().fillna(0.0) / 3600.0
    df["carrier_handover_days"] = (df["carrier_ts"] - df["purchase_ts"]).dt.days.fillna(0.0).astype(float)
    df["freight_ratio"] = df["freight_total"] / np.maximum(df["items_gmv"], 1.0)
    df["price_per_item_log"] = np.log1p(np.maximum(df["items_gmv"] / np.maximum(df["items_cnt"], 1), 0.0))
    df["payment_log"] = np.log1p(np.maximum(df["payment_total"], 0.0))
    df["avg_weight_log"] = np.log1p(np.maximum(df["avg_weight_g"].fillna(0.0), 0.0))
    df["avg_photos_qty"] = df["avg_photos_qty"].fillna(0.0)
    df["is_credit_card"] = (df["primary_payment_type"] == "credit_card").astype(float)
    df["is_boleto"] = (df["primary_payment_type"] == "boleto").astype(float)
    df["delay_positive_days"] = np.maximum(df["delivery_delay_days"].astype(float), 0.0)

    train_mask = df["purchase_ts"] < pd.Timestamp("2018-05-01")
    test_mask = df["purchase_ts"] >= pd.Timestamp("2018-05-01")

    train_df = df[train_mask].copy().reset_index(drop=True)
    test_df = df[test_mask].copy().reset_index(drop=True)

    # Split train into strict temporal train_tr (80%) and val (20%) BEFORE target encoding (zero val leakage)
    split_idx = int(len(train_df) * 0.8)
    tr_sub = train_df.iloc[:split_idx].copy()
    va_sub = train_df.iloc[split_idx:].copy()

    def apply_target_encoding(fit_df: pd.DataFrame, target_dfs: list[pd.DataFrame]):
        global_rate = float(fit_df["is_low_csat"].mean())
        cat_stats = fit_df.groupby("category_en")["is_low_csat"].agg(["count", "sum"])
        cat_smooth = (cat_stats["sum"] + 30.0 * global_rate) / (cat_stats["count"] + 30.0)
        state_stats = fit_df.groupby("customer_state")["is_low_csat"].agg(["count", "sum"])
        state_smooth = (state_stats["sum"] + 50.0 * global_rate) / (state_stats["count"] + 50.0)
        for part in target_dfs:
            part["cat_low_csat_rate"] = part["category_en"].map(cat_smooth).fillna(global_rate)
            part["state_low_csat_rate"] = part["customer_state"].map(state_smooth).fillna(global_rate)

    # Fit encodings on tr_sub for validation, early stopping, and threshold selection
    apply_target_encoding(tr_sub, [tr_sub, va_sub, test_df])

    feature_cols = [
        "delivery_delay_days",
        "delay_positive_days",
        "delivery_lead_days",
        "estimated_lead_days",
        "carrier_handover_days",
        "approval_hours",
        "items_cnt",
        "price_per_item_log",
        "payment_log",
        "freight_ratio",
        "max_installments",
        "avg_weight_log",
        "avg_photos_qty",
        "same_state_flag",
        "is_credit_card",
        "is_boleto",
        "cat_low_csat_rate",
        "state_low_csat_rate",
    ]

    X_tr = tr_sub[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_tr = tr_sub["is_low_csat"].to_numpy(dtype=np.int32)
    X_va = va_sub[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_va = va_sub["is_low_csat"].to_numpy(dtype=np.int32)
    X_test = test_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_test = test_df["is_low_csat"].to_numpy(dtype=np.int32)
    y_train = train_df["is_low_csat"].to_numpy(dtype=np.int32)

    # Simple operational rule baseline on holdout test: delivery_delay_days > 0
    rule_preds = (test_df["delivery_delay_days"].to_numpy() > 0).astype(int)
    delay_rule_metrics = {
        "precision": round(float(precision_score(y_test, rule_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, rule_preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, rule_preds, zero_division=0)), 4),
        "targeted_share_pct": round(100.0 * float(rule_preds.mean()), 2),
    }

    # Baseline: Logistic Regression fitted on tr_sub (same leak-free encodings)
    lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=300, random_state=42))])
    lr.fit(X_tr, y_tr)
    p_lr_test = lr.predict_proba(X_test)[:, 1]

    # LightGBM
    clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=6,
        verbose=-1,
    )
    clf.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    p_va = clf.predict_proba(X_va)[:, 1]
    p_lgb_test = clf.predict_proba(X_test)[:, 1]

    # Select optimal F1 threshold strictly on validation split
    precs, recs, thrs = precision_recall_curve(y_va, p_va)
    f1s = 2.0 * precs[:-1] * recs[:-1] / np.maximum(precs[:-1] + recs[:-1], 1e-12)
    best_thr = float(round(thrs[int(np.argmax(f1s))], 2))

    def eval_at_thr(y_t, probs, thr):
        preds = (probs >= thr).astype(int)
        return {
            "threshold": thr,
            "precision": round(float(precision_score(y_t, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_t, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_t, preds, zero_division=0)), 4),
            "targeted_share_pct": round(100.0 * float(preds.mean()), 2),
        }

    ml_report = {
        "train_orders": int(len(tr_sub)),
        "val_orders": int(len(va_sub)),
        "test_orders": int(len(test_df)),
        "train_low_csat_rate_pct": round(100.0 * float(y_train.mean()), 2),
        "test_low_csat_rate_pct": round(100.0 * float(y_test.mean()), 2),
        "delay_gt_0_rule": delay_rule_metrics,
        "logistic_regression": {
            "roc_auc": round(float(roc_auc_score(y_test, p_lr_test)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p_lr_test)), 4),
        },
        "lightgbm": {
            "best_iteration": int(clf.best_iteration_),
            "roc_auc": round(float(roc_auc_score(y_test, p_lgb_test)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p_lgb_test)), 4),
            "default_thr_050": eval_at_thr(y_test, p_lgb_test, 0.50),
            "optimal_thr": eval_at_thr(y_test, p_lgb_test, best_thr),
        },
    }
    artifacts = {
        "y_test": y_test,
        "p_lr": p_lr_test,
        "p_lgb": p_lgb_test,
        "best_thr": best_thr,
        "feature_cols": feature_cols,
        "importances": clf.booster_.feature_importance(importance_type="gain"),
    }
    return ml_report, artifacts


def plot_dashboard(metrics: dict, monthly: pd.DataFrame, ml_art: dict, out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: Delivery delay bucket vs CSAT (%)
    ax = axes[0, 0]
    buckets = pd.DataFrame(metrics["csat_sla"]["delay_buckets"])
    colors = ["#2e8b57", "#3b82f6", "#f59e0b", "#ea580c", "#dc2626", "#991b1b"]
    bars = ax.bar(range(len(buckets)), buckets["csat_pct"], color=colors)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels(buckets["delay_bucket"], rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("CSAT (оценка 4–5★), %")
    ax.set_title("Влияние просрочки доставки на CSAT (N = 95.8 тыс.)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    for b, cnt in zip(bars, buckets["orders"]):
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel 2: Monthly GMV & AOV
    ax = axes[0, 1]
    x = np.arange(len(monthly))
    ax.bar(x, monthly["gmv"] / 1e6, color="#1f4e79", alpha=0.85, label="GMV, млн BRL")
    ax2 = ax.twinx()
    ax2.plot(x, monthly["aov"], color="#d97706", marker="o", linewidth=2.0, markersize=4, label="AOV, BRL")
    ax.set_xticks(x[::3])
    ax.set_xticklabels(monthly["order_month"].iloc[::3], rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("GMV, млн BRL", color="#1f4e79")
    ax2.set_ylabel("Средний чек (AOV), BRL", color="#d97706")
    ax2.set_ylim(100, 220)
    ax.set_title("Динамика GMV и среднего чека (2017-01 — 2018-08)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8.5, loc="upper left")

    # Panel 3: Precision-Recall curve for Low-CSAT risk model
    ax = axes[1, 0]
    y_t = ml_art["y_test"]
    for label, probs, col in [
        (f"LogisticRegression (PR-AUC={metrics['low_csat_ml']['logistic_regression']['pr_auc']:.4f})", ml_art["p_lr"], "#6c757d"),
        (f"LightGBM (PR-AUC={metrics['low_csat_ml']['lightgbm']['pr_auc']:.4f})", ml_art["p_lgb"], "#1f4e79"),
    ]:
        pr, rc, _ = precision_recall_curve(y_t, probs)
        ax.plot(rc, pr, linewidth=2.0, color=col, label=label)
    d50 = metrics["low_csat_ml"]["lightgbm"]["default_thr_050"]
    opt = metrics["low_csat_ml"]["lightgbm"]["optimal_thr"]
    ax.scatter([d50["recall"]], [d50["precision"]], s=65, color="#dc2626", zorder=5, label=f"p0=0.50 (Recall={d50['recall']*100:.1f}%, F1={d50['f1']:.3f})")
    ax.scatter([opt["recall"]], [opt["precision"]], s=75, color="#16a34a", zorder=5, label=f"p*={opt['threshold']:.2f} (Recall={opt['recall']*100:.1f}%, F1={opt['f1']:.3f})")
    ax.set_xlabel("Recall (охват негативных заказов)")
    ax.set_ylabel("Precision")
    ax.set_title("PR-кривая скоринга низкого CSAT (holdout май–авг 2018)", fontsize=11, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    # Panel 4: Top-10 operational drivers of Low CSAT
    ax = axes[1, 1]
    imp_df = (
        pd.DataFrame({"feature": ml_art["feature_cols"], "gain": ml_art["importances"]})
        .sort_values("gain", ascending=True)
        .tail(10)
    )
    imp_pct = 100.0 * imp_df["gain"] / max(ml_art["importances"].sum(), 1e-9)
    ax.barh(imp_df["feature"], imp_pct, color="#2b6cb0")
    ax.set_xlim(0, imp_pct.max() * 1.16)
    ax.set_xlabel("Доля Gain, %")
    ax.set_title("Топ-10 факторов риска низкого CSAT (LightGBM Gain)", fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for i, val in enumerate(imp_pct):
        ax.text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    olist_dir = resolve_olist_dir()
    print(f"[1/3] Building SQL order mart from {olist_dir} ...")
    mart = build_orders_mart(olist_dir)
    pa_metrics, rev, monthly = compute_product_analytics(mart)

    print("[2/3] Training temporal Low-CSAT risk model (LogReg vs LightGBM) ...")
    ml_metrics, ml_art = train_low_csat_risk_model(rev)

    full_metrics = {
        "dataset": "Olist Brazilian E-Commerce (2016-09 — 2018-10, 8 relational tables)",
        **pa_metrics,
        "low_csat_ml": ml_metrics,
    }
    with open(PROJECT_DIR / "ecommerce_metrics.json", "w", encoding="utf-8") as f:
        json.dump(full_metrics, f, ensure_ascii=False, indent=2)

    # Save lightweight BI & scoring slices for interactive Streamlit dashboard
    bi_dir = PROJECT_DIR / "artifacts"
    bi_dir.mkdir(parents=True, exist_ok=True)
    rev[
        [
            "order_month",
            "customer_state",
            "category_en",
            "payment_total",
            "delivery_delay_days",
            "review_score",
            "is_satisfied",
            "is_low_csat",
            "is_delayed",
        ]
    ].to_parquet(bi_dir / "orders_bi_mart.parquet", index=False)
    pd.DataFrame(
        {
            "y_true": ml_art["y_test"].astype(np.int8),
            "p_lgb": ml_art["p_lgb"].astype(np.float32),
            "is_delayed": (rev.sort_values(["purchase_ts", "order_id"]).loc[lambda d: d["purchase_ts"] >= pd.Timestamp("2018-05-01"), "delivery_delay_days"].to_numpy() > 0).astype(np.int8),
        }
    ).to_parquet(bi_dir / "holdout_scores.parquet", index=False)

    print("[3/3] Rendering dashboard ...")
    plot_dashboard(full_metrics, monthly, ml_art, PROJECT_DIR / "ecommerce_dashboard.png")
    print(json.dumps(full_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
